"""Tests for the aggressive strategy set (donchian_breakout, vol_breakout, momentum_rotation)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from coinbot.core.types import Style
from coinbot.strategies.aggressive.donchian_breakout import DonchianBreakout
from coinbot.strategies.aggressive.momentum_rotation import MomentumRotation
from coinbot.strategies.aggressive.vol_breakout import VolatilityBreakout
from coinbot.strategies.base import align_frames, check_prepare_causal, create_strategy
from coinbot.strategies.testing import drive, synthetic_ohlcv

PLAIN = (float, int, str, bool, type(None))


# ----------------------------------------------------------------------------- helpers
def _path(drifts: list[tuple[int, float]], noise: float, seed: int, wave: float = 0.0, period: int = 80):
    """Log-price path made of (n_bars, drift_per_bar) segments + sine pullbacks + noise."""
    rng = np.random.default_rng(seed)
    steps = np.concatenate([np.full(n, d) for n, d in drifts])
    t = np.arange(len(steps))
    logp = np.cumsum(steps + rng.normal(0.0, noise, len(steps))) + wave * np.sin(2 * np.pi * t / period)
    return 3_000_000.0 * np.exp(logp)


def _assert_plain(obj, where="state"):
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert type(k) is str, f"{where}: non-str key {k!r}"
            _assert_plain(v, f"{where}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _assert_plain(v, f"{where}[{i}]")
    else:
        assert type(obj) in PLAIN, f"{where}: {type(obj).__name__} is not a plain JSON type"


def _drive_strict(strategy, frames, **kw):
    """drive() + check after every bar that ctx.state holds only plain python types."""
    orig = strategy.on_bar

    def on_bar(ctx):
        sig = orig(ctx)
        _assert_plain(ctx.state)
        return sig

    strategy.on_bar = on_bar  # type: ignore[method-assign]
    try:
        return drive(strategy, frames, **kw)
    finally:
        del strategy.on_bar


def _entries(w: pd.Series) -> pd.Series:
    return (w > 0) & (w.shift(1, fill_value=0.0) <= 0)


def _session(index: pd.DatetimeIndex, offset_h: int = 9) -> pd.Index:
    return (index + pd.Timedelta(hours=offset_h)).floor("D")


# ----------------------------------------------------------------------------- registry
@pytest.mark.parametrize(
    "name,cls,tf",
    [
        ("donchian_breakout", DonchianBreakout, "4h"),
        ("vol_breakout", VolatilityBreakout, "1h"),
        ("momentum_rotation", MomentumRotation, "1d"),
    ],
)
def test_registry(name, cls, tf):
    s = create_strategy(name)
    assert isinstance(s, cls)
    assert s.style is Style.AGGRESSIVE
    assert s.timeframe == tf
    assert s.warmup_bars > 0
    assert 3 <= len(s.default_params) <= 8
    assert cls.__doc__ and "Stop" in cls.__doc__
    with pytest.raises(ValueError):
        create_strategy(name, params={"no_such_param": 1})


# ----------------------------------------------------------------------------- donchian
@pytest.fixture(scope="module")
def trend_4h():
    closes = _path([(800, 0.003), (800, -0.003)], noise=0.006, seed=7, wave=0.06)
    return synthetic_ohlcv(closes, freq="4h", start="2022-01-01")


def test_donchian_causal(trend_4h):
    s = DonchianBreakout()
    check_prepare_causal(s, {"btc_jpy": trend_4h})
    s2 = DonchianBreakout(params={"adx_min": 20.0, "target_vol": 0.8})
    check_prepare_causal(s2, {"btc_jpy": trend_4h}, cuts=[150, 401, 999, 1500])


def test_donchian_long_in_uptrend_flat_in_downtrend(trend_4h):
    s = DonchianBreakout()
    out = _drive_strict(s, {"btc_jpy": trend_4h}, fee=0.001)
    w = out["w_btc_jpy"]
    up = w.iloc[300:800]
    down = w.iloc[1000:]
    assert (up > 0).mean() > 0.5, f"long only {(up > 0).mean():.0%} of the uptrend"
    assert (down > 0).mean() < 0.05, f"long {(down > 0).mean():.0%} of the downtrend"
    assert w.max() <= 1.0 + 1e-9
    assert out["equity"].iloc[-1] > 1_000_000.0  # rode the trend, cut the decline
    assert _entries(w).sum() >= 2


def test_donchian_stop_is_ratcheting_and_below_price(trend_4h):
    s = DonchianBreakout()
    prepared = s.prepare({"btc_jpy": trend_4h.copy()})
    seen: list[tuple[int, float]] = []
    orig = s.on_bar

    def spy(ctx):
        sig = orig(ctx)
        if "btc_jpy" in sig.stops:
            seen.append((ctx.i, sig.stops["btc_jpy"]))
            assert sig.stops["btc_jpy"] < ctx.price("btc_jpy")
        return sig

    s.on_bar = spy  # type: ignore[method-assign]
    out = drive(s, {"btc_jpy": trend_4h})
    assert seen
    w = out["w_btc_jpy"].to_numpy()
    for (i0, st0), (i1, st1) in zip(seen, seen[1:]):
        same_trade = i1 == i0 + 1 and w[i0] > 0 and w[i1] > 0 and not _entries(out["w_btc_jpy"]).iloc[i1]
        if same_trade:
            assert st1 >= st0 - 1e-6, "chandelier stop moved down within a trade"
    assert np.isfinite(prepared["btc_jpy"]["dc_upper"].iloc[-1])


def test_donchian_multi_symbol_with_late_listing(trend_4h):
    late = trend_4h.copy()
    late.iloc[:400] = np.nan
    frames = {"btc_jpy": trend_4h, "eth_jpy": late * 0.05}
    s = DonchianBreakout(symbols=["btc_jpy", "eth_jpy"])
    check_prepare_causal(s, frames, cuts=[200, 399, 400, 650, 1200])
    out = _drive_strict(s, frames, fee=0.001)
    assert (out["w_eth_jpy"].iloc[:401] == 0).all()
    assert (out.filter(like="w_").sum(axis=1) <= 1.0 + 1e-6).all()
    assert (out["w_eth_jpy"] > 0).any()


def test_donchian_pyramids_into_confirmed_trend(trend_4h):
    s = DonchianBreakout(params={"pyramid": 2})
    out = _drive_strict(s, {"btc_jpy": trend_4h})
    w = out["w_btc_jpy"]
    ent = _entries(w)
    assert ent.any()
    # every breakout buys half a slot ...
    assert np.allclose(w[ent], 0.5, atol=0.02)
    # ... and confirmed trends are topped up to the full slot, never beyond it
    assert out["note"].str.contains("btc_jpy:add2").any()
    assert w.max() == pytest.approx(1.0, abs=0.02)
    assert w.max() <= 1.0 + 1e-9
    assert not out["note"].str.contains("add3").any()
    # without pyramiding the breakout buys the full slot at once
    w1 = drive(DonchianBreakout(params={"pyramid": 1}), {"btc_jpy": trend_4h})["w_btc_jpy"]
    assert np.allclose(w1[_entries(w1)], 1.0, atol=0.02)


# ----------------------------------------------------------------------------- vol breakout
@pytest.fixture(scope="module")
def hourly():
    # 120 days of 1h bars starting mid-session (05:00 UTC = 14:00 JST), drifting up
    closes = _path([(120 * 24, 0.0004)], noise=0.006, seed=11)
    return synthetic_ohlcv(closes, freq="1h", start="2022-01-01 05:00", seed=3)


def test_vol_breakout_causal_mid_session_cuts(hourly):
    s = VolatilityBreakout()
    sess = _session(hourly.index)
    first_bar = pd.Series(sess, index=hourly.index).ne(pd.Series(sess, index=hourly.index).shift(1))
    cuts = [200, 517, 1003, 1500, 2222, 2700]
    assert not any(first_bar.iloc[c] for c in cuts)  # cuts really fall mid-session
    check_prepare_causal(s, {"btc_jpy": hourly}, cuts=cuts)
    # also around session edges (first and last bar of a session) and other params
    edges = [int(np.flatnonzero(first_bar.to_numpy())[k]) for k in (5, 20, 60)]
    cuts2 = edges + [e - 1 for e in edges]
    check_prepare_causal(VolatilityBreakout(params={"trend_sessions": 0}), {"btc_jpy": hourly}, cuts=cuts2)
    check_prepare_causal(VolatilityBreakout(params={"session_offset_hours": 0}), {"btc_jpy": hourly}, cuts=cuts)


def test_vol_breakout_session_columns(hourly):
    s = VolatilityBreakout()
    df = s.prepare({"btc_jpy": hourly.copy()})["btc_jpy"]
    sess = _session(hourly.index)
    day = sess.unique()[10]
    rows = df[sess == day]
    prev = hourly[sess == sess.unique()[9]]
    assert len(rows) == 24 and len(prev) == 24
    assert rows["sess_open"].nunique() == 1
    assert rows["sess_open"].iloc[0] == pytest.approx(rows["open"].iloc[0])
    assert rows.index[0].hour == 15  # session starts 00:00 JST = 15:00 UTC
    assert rows["prev_range"].iloc[0] == pytest.approx(prev["high"].max() - prev["low"].min())
    assert rows["sess_last"].tolist() == [0.0] * 23 + [1.0]
    # first (partial) session -> no previous range
    assert df["prev_range"].iloc[:30].isna().all()


CLASSIC_VB = {"k": 0.5, "stop_k": 0.5, "target_risk": 0.03, "hold_k": 99.0}  # no carry


def test_vol_breakout_flat_at_session_end_and_one_entry_per_session(hourly):
    s = VolatilityBreakout(params=CLASSIC_VB)
    out = _drive_strict(s, {"btc_jpy": hourly}, fee=0.001)
    w = out["w_btc_jpy"]
    sess = pd.Series(_session(out.index), index=out.index)
    boundary = sess.ne(sess.shift(-1)) & sess.shift(-1).notna()  # last bar of a session
    assert (w[boundary] == 0).all(), "position carried across a session boundary"
    held = w > 0
    crosses = held & held.shift(-1, fill_value=False) & boundary
    assert not crosses.any()
    first = sess.ne(sess.shift(1))
    ent = _entries(w)
    # holding on the first bar of a session only if it entered on that very bar
    assert (~held[first] | ent[first]).all()
    assert out["note"][ent].str.contains("breakout").all()
    per_session = ent.groupby(sess).sum()
    assert per_session.max() <= 1
    n_days = len(per_session)
    assert 5 <= ent.sum() <= n_days


def test_vol_breakout_stop_and_sizing(hourly):
    s = VolatilityBreakout(params={"target_risk": 0.002})  # tiny risk budget -> small size
    df = s.prepare({"btc_jpy": hourly.copy()})["btc_jpy"]
    out = drive(s, {"btc_jpy": hourly})
    w = out["w_btc_jpy"]
    ent = _entries(w)
    assert ent.any()
    expect = np.minimum(1.0, 0.002 / (df["prev_range"] / df["close"]))[ent]
    assert np.allclose(w[ent], expect, rtol=0.02)
    # a stopped-out position is not re-entered in the same session
    stopped = out["stopped"] != ""
    sess = pd.Series(_session(out.index), index=out.index)
    for t in out.index[stopped]:
        later = (sess == sess[t]) & (out.index > t)
        assert not ent[later].any()


def test_vol_breakout_carries_only_strong_closes(hourly):
    s = VolatilityBreakout(params={"hold_k": 0.0, "k": 0.5, "stop_k": 1.0})
    df = s.prepare({"btc_jpy": hourly.copy()})["btc_jpy"]
    out = _drive_strict(s, {"btc_jpy": hourly})
    w = out["w_btc_jpy"]
    sess = pd.Series(_session(out.index), index=out.index)
    last = sess.ne(sess.shift(-1)) & sess.shift(-1).notna()
    held_at_end = (w > 0) & last
    assert held_at_end.any(), "never carried a position overnight"
    strong = df["close"] >= df["sess_open"] + 0.0 * df["prev_range"]
    # carried past a session end only when that session closed strong (>= its open)
    assert strong[held_at_end].all()
    # and every weak-closing session end with a position is an exit
    weak_end = last & ~strong & (w.shift(1, fill_value=0.0) > 0)
    assert (w[weak_end] == 0).all()
    assert out["note"].str.contains("btc_jpy:carry").any()
    assert _entries(w).groupby(sess).sum().max() <= 1


def test_vol_breakout_carry_stop_ratchets(hourly):
    s = VolatilityBreakout(params={"hold_k": -5.0, "k": 0.3, "stop_k": 1.0})  # carry nearly always
    stops: list[tuple[int, float]] = []
    orig = s.on_bar

    def spy(ctx):
        sig = orig(ctx)
        if "btc_jpy" in sig.stops:
            stops.append((ctx.i, sig.stops["btc_jpy"]))
            assert sig.stops["btc_jpy"] < ctx.price("btc_jpy") * 1.5
        return sig

    s.on_bar = spy  # type: ignore[method-assign]
    out = drive(s, {"btc_jpy": hourly})
    w = out["w_btc_jpy"].to_numpy()
    ent = _entries(out["w_btc_jpy"]).to_numpy()
    assert stops
    for (i0, a), (i1, b) in zip(stops, stops[1:]):
        if i1 == i0 + 1 and w[i0] > 0 and not ent[i1]:
            assert b >= a - 1e-6, "stop lowered within a carried trade"
    # long multi-session holds happen, and a position never outlives its stop/exit logic
    sess = pd.Series(_session(out.index), index=out.index)
    held_sessions = (out["w_btc_jpy"] > 0).groupby(sess).any()
    assert held_sessions.rolling(3).sum().max() >= 3


def test_vol_breakout_max_weight_shares_room(hourly):
    closes = _path([(120 * 24, 0.0004)], noise=0.006, seed=99) * 0.05
    other = synthetic_ohlcv(closes, freq="1h", start="2022-01-01 05:00", seed=4)
    frames = {"btc_jpy": hourly, "eth_jpy": other}
    s = VolatilityBreakout(symbols=["btc_jpy", "eth_jpy"], params={"max_weight": 1.0, "k": 0.3})
    check_prepare_causal(s, frames, cuts=[300, 1200, 2500])
    out = _drive_strict(s, frames, fee=0.001)
    w = out.filter(like="w_")
    assert (w.sum(axis=1) <= 1.0 + 1e-6).all()
    assert w.max().max() > 0.6  # a lone breakout may use more than 1/n of the sleeve
    s2 = VolatilityBreakout(symbols=["btc_jpy", "eth_jpy"], params={"k": 0.3})  # default cap 1/n
    w2 = drive(s2, frames).filter(like="w_")
    for col in w2:  # entry size is capped at 1/n (held positions may drift above it)
        assert (w2[col][_entries(w2[col])] <= 0.5 + 1e-6).all()
    for col in w:
        assert (w[col][_entries(w[col])] <= 1.0 + 1e-6).all()


# ----------------------------------------------------------------------------- momentum rotation
SYMS = ["btc_jpy", "eth_jpy", "xrp_jpy"]


@pytest.fixture(scope="module")
def rotation_frames():
    a = _path([(210, 0.010), (210, -0.010)], noise=0.012, seed=1)
    b = _path([(210, -0.004), (210, 0.012)], noise=0.012, seed=2)
    c = _path([(420, -0.005)], noise=0.012, seed=3)
    fa = synthetic_ohlcv(a, freq="1D", seed=1, wick=0.01)
    fb = synthetic_ohlcv(b, freq="1D", seed=2, wick=0.01)
    fc = synthetic_ohlcv(c, freq="1D", seed=3, wick=0.01)
    fc.iloc[:120] = np.nan  # listed later
    return {"btc_jpy": fa, "eth_jpy": fb, "xrp_jpy": fc}


def test_momentum_causal(rotation_frames):
    check_prepare_causal(MomentumRotation(symbols=SYMS), rotation_frames, cuts=[60, 119, 120, 150, 260, 400])
    check_prepare_causal(MomentumRotation(symbols=SYMS, params={"vol_adjust": True, "regime_n": 0}), rotation_frames)


def test_momentum_rotates_from_leader_a_to_b(rotation_frames):
    # regime filter off: the market proxy (btc_jpy = coin a) turns down in phase 2
    s = MomentumRotation(symbols=SYMS, params={"regime_n": 0})
    out = _drive_strict(s, rotation_frames, fee=0.001)
    wa, wb, wc = out["w_btc_jpy"], out["w_eth_jpy"], out["w_xrp_jpy"]
    phase1, phase2 = slice(100, 205), slice(300, 420)
    assert (wa.iloc[phase1] > 0).mean() > 0.8
    assert (wb.iloc[phase1] == 0).all()
    assert (wb.iloc[phase2] > 0).mean() > 0.8
    assert (wa.iloc[phase2] == 0).all()
    assert (wc.iloc[:121] == 0).all()  # not tradable before listing
    assert (out.filter(like="w_").sum(axis=1) <= 1.0 + 1e-6).all()
    assert out["note"].str.contains("btc_jpy:exit").any() or out["stopped"].str.contains("btc_jpy").any()
    assert out["note"].str.contains("eth_jpy:enter").any()


def test_momentum_never_holds_non_positive_score(rotation_frames):
    s = MomentumRotation(symbols=SYMS, params={"regime_n": 0})
    out = drive(s, rotation_frames, fee=0.001)
    prepared = s.prepare(align_frames({k: v.copy() for k, v in rotation_frames.items()}))
    for sym in SYMS:
        held = out[f"w_{sym}"] > 0
        score = prepared[sym]["score"]
        sma = prepared[sym]["sma"]
        close = prepared[sym]["close"]
        assert (score[held] > 0).all(), f"{sym} held with score <= 0"
        assert (close[held] > sma[held]).all(), f"{sym} held below its SMA"


def test_momentum_cash_in_broad_downtrend():
    frames = {
        sym: synthetic_ohlcv(_path([(150, 0.006), (300, -0.008)], noise=0.015, seed=20 + i), freq="1D", seed=i)
        for i, sym in enumerate(SYMS)
    }
    out = _drive_strict(MomentumRotation(symbols=SYMS), frames, fee=0.001)
    w = out.filter(like="w_")
    assert (w.iloc[60:150].sum(axis=1) > 0).mean() > 0.5  # invested in the bull phase
    assert (w.iloc[250:] == 0).all().all()  # cash in the bear phase


def test_momentum_switch_margin_limits_churn():
    # two coins on nearly identical trends -> the rank flips constantly
    base = _path([(400, 0.006)], noise=0.0, seed=0)
    rng = np.random.default_rng(5)
    frames = {
        "btc_jpy": synthetic_ohlcv(base * np.exp(rng.normal(0, 0.01, 400)), freq="1D", seed=1),
        "eth_jpy": synthetic_ohlcv(base * np.exp(rng.normal(0, 0.01, 400)), freq="1D", seed=2),
    }

    def switches(margin: float) -> int:
        s = MomentumRotation(
            symbols=["btc_jpy", "eth_jpy"],
            params={"top_k": 1, "switch_margin": margin, "atr_mult": 50.0},
        )
        out = drive(s, frames)
        return int(sum(_entries(out[f"w_{x}"]).sum() for x in s.symbols))

    loose, tight = switches(0.0), switches(0.05)
    assert tight == 1  # entered once, then kept the incumbent despite rank flips
    assert loose >= 10  # without a margin it flips back and forth
    # the margin also applies to cash: a slot is only filled if score > switch_margin
    assert switches(10.0) == 0


def test_momentum_single_symbol_and_hold_signal(rotation_frames):
    s = MomentumRotation(symbols=["btc_jpy"], params={"top_k": 1})
    kinds: list[str] = []
    orig = s.on_bar

    def spy(ctx):
        sig = orig(ctx)
        kinds.append("hold" if sig.weights is None else "trade")
        exiting = sig.weights is not None and not sig.weights.get("btc_jpy")
        if ctx.is_long("btc_jpy") and not exiting:
            assert "btc_jpy" in sig.stops  # stop re-emitted every bar while long
        return sig

    s.on_bar = spy  # type: ignore[method-assign]
    out = drive(s, {"btc_jpy": rotation_frames["btc_jpy"]})
    assert (out["w_btc_jpy"].iloc[100:200] > 0.99).all()
    # nothing changes on most bars -> Signal.hold, no rebalancing churn
    assert kinds.count("trade") <= 10
    assert kinds.count("hold") > 400


def test_momentum_regime_filter_goes_to_cash_when_market_weak(rotation_frames):
    # coin a (btc_jpy, the market proxy) tops at bar 210; coin b rallies afterwards
    s = MomentumRotation(symbols=SYMS, params={"regime_n": 50})
    out = _drive_strict(s, rotation_frames, fee=0.001)
    prepared = s.prepare(align_frames({k: v.copy() for k, v in rotation_frames.items()}))
    mkt = prepared["btc_jpy"]["close"]
    weak = mkt <= mkt.rolling(50).mean()
    total = out.filter(like="w_").sum(axis=1)
    # holding anything only while the market proxy is above its SMA (exits fill at the
    # next bar, so look at weights one bar after a weak close)
    after_weak = weak.shift(1, fill_value=False)
    assert (total[after_weak & weak] == 0).all()
    assert (total.iloc[100:205] > 0).mean() > 0.8  # invested while the market is strong
    # coin b's late rally is skipped while btc is in its bear phase
    assert (out["w_eth_jpy"][weak & after_weak] == 0).all()
    check_prepare_causal(s, rotation_frames, cuts=[60, 120, 260, 400])


# ----------------------------------------------------------------------------- param variants
@pytest.mark.parametrize(
    "name,params",
    [
        ("donchian_breakout", {"adx_min": 20.0, "target_vol": 0.5, "trend_n": 0}),
        ("vol_breakout", {"trend_sessions": 0, "stop_k": 0.0, "target_risk": 0.0}),
        ("vol_breakout", {"session_offset_hours": 0, "k": 0.3}),
        ("vol_breakout", {"hold_k": 0.0, "stop_k": 1.0, "target_risk": 0.03}),
        ("donchian_breakout", {"pyramid": 3, "atr_mult": 4.0}),
        ("momentum_rotation", {"vol_adjust": True, "switch_margin": 0.3, "top_k": 3}),
        ("momentum_rotation", {"regime_n": 0, "rebalance_bars": 7, "top_k": 1}),
    ],
)
def test_param_variants_drive_cleanly(name, params, trend_4h, hourly, rotation_frames):
    s = create_strategy(name, params=params)
    if name == "momentum_rotation":
        s = create_strategy(name, symbols=SYMS, params=params)
        frames = rotation_frames
    else:
        frames = {"btc_jpy": trend_4h if name == "donchian_breakout" else hourly}
    out = _drive_strict(s, frames, fee=0.001)
    w = out.filter(like="w_")
    assert (w.sum(axis=1) <= 1.0 + 1e-6).all()
    assert (w > 0).any().any(), f"{name} {params} never traded"
