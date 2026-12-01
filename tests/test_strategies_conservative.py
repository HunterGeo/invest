"""Tests for the conservative strategy set: trend_fast, trend_slow, dip_buy."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from coinbot.core.types import Style
from coinbot.strategies.base import (
    STRATEGY_REGISTRY,
    Strategy,
    align_frames,
    check_prepare_causal,
    create_strategy,
    load_all_strategies,
)
from coinbot.strategies.conservative._common import bars_per_day, donchian_state, quantize_level
from coinbot.strategies.conservative.dip_buy import DipBuy
from coinbot.strategies.conservative.trend_fast import TrendFast
from coinbot.strategies.conservative.trend_slow import TrendSlow
from coinbot.strategies.testing import drive, synthetic_ohlcv

FEE = 0.001  # ~0.1% per side incl. slippage
SYM = "btc_jpy"
SYM2 = "eth_jpy"
FREQ = {"4h": "4h", "1d": "1D"}


# ----------------------------------------------------------------------------- path builders
def _gbm_log(n: int, mu: float, sigma: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.cumsum(rng.normal(mu, sigma, n))


def bars(closes: np.ndarray, tf: str, seed: int = 0, start: str = "2021-01-01") -> pd.DataFrame:
    wick = 0.01 if tf == "1d" else 0.004
    return synthetic_ohlcv(closes, start=start, freq=FREQ[tf], wick=wick, seed=seed)


def uptrend(n: int, tf: str, seed: int = 0) -> np.ndarray:
    mu, sig = (0.004, 0.015) if tf == "1d" else (0.0008, 0.006)
    return 100.0 * np.exp(_gbm_log(n, mu, sig, seed))


def downtrend(n: int, tf: str, seed: int = 0) -> np.ndarray:
    mu, sig = (-0.004, 0.015) if tf == "1d" else (-0.0015, 0.006)
    return 100.0 * np.exp(_gbm_log(n, mu, sig, seed))


def crash(n_up: int, n_down: int, n_rec: int, tf: str, seed: int = 0) -> np.ndarray:
    """Steady rise, -50% in ``n_down`` bars, then a slow recovery."""
    lp = np.concatenate(
        [
            np.linspace(0.0, 0.7, n_up),
            np.linspace(0.7, 0.7 + np.log(0.5), n_down),
            np.linspace(0.7 + np.log(0.5), 0.6, n_rec),
        ]
    )
    noise = 0.01 if tf == "1d" else 0.004
    return 100.0 * np.exp(lp + _gbm_log(len(lp), 0.0, noise, seed))


def uptrend_with_dips(n: int = 2400, seed: int = 7, depth: float = 0.08, every: int = 90) -> np.ndarray:
    """4h bars: up-drifting market with a sharp V-shaped dip (4 bars down, 6 back)
    every ``every`` bars after the dip-buy warm-up."""
    lp = _gbm_log(n, 0.0006, 0.005, seed)
    dips = np.zeros(n)
    for k in range(800, n - 20, every):
        dips[k : k + 4] += np.linspace(0.0, np.log(1 - depth), 4)
        dips[k + 4 : k + 10] += np.linspace(np.log(1 - depth), 0.0, 6)
    return 100.0 * np.exp(lp + dips)


# ----------------------------------------------------------------------------- helpers
def run(strategy: Strategy, frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    return drive(strategy, frames, fee=FEE)


def max_drawdown(x: pd.Series | np.ndarray) -> float:
    a = np.asarray(x, dtype=float)
    return float((1.0 - a / np.maximum.accumulate(a)).max())


def entries(w: pd.Series) -> int:
    on = w > 1e-9
    return int((on & ~on.shift(1, fill_value=False)).sum())


TRENDS = [TrendFast, TrendSlow]
ALL = [TrendFast, TrendSlow, DipBuy]


# ----------------------------------------------------------------------------- registry / contract
@pytest.mark.parametrize(
    "name,cls,tf",
    [("trend_fast", TrendFast, "4h"), ("trend_slow", TrendSlow, "1d"), ("dip_buy", DipBuy, "4h")],
)
def test_registry_exposes_strategy(name, cls, tf):
    s = create_strategy(name)
    assert isinstance(s, cls)
    assert STRATEGY_REGISTRY[name] is cls
    assert s.style is Style.CONSERVATIVE
    assert s.timeframe == tf
    assert s.symbols == ["btc_jpy", "eth_jpy"]
    assert 3 <= len(cls.default_params) <= 7
    assert s.warmup_bars > 0
    assert cls.__doc__ and len(cls.__doc__) > 200
    with pytest.raises(ValueError):
        create_strategy(name, params={"no_such_param": 1})


def test_exactly_three_conservative_strategies():
    reg = load_all_strategies()
    cons = {n for n, c in reg.items() if c.style is Style.CONSERVATIVE}
    assert cons == {"trend_fast", "trend_slow", "dip_buy"}


def test_quantize_level_hysteresis():
    step, top = 0.25, 1.0
    assert quantize_level(0.83, 0.0, step, top) == 0.75  # from flat: floor
    assert quantize_level(0.10, 0.0, step, top) == 0.0
    assert quantize_level(0.78, 0.5, step, top) == 0.5  # just over the boundary: stay
    assert quantize_level(0.82, 0.5, step, top) == 0.75  # cleared by band: step up
    assert quantize_level(0.45, 0.5, step, top) == 0.5  # just under: stay
    assert quantize_level(0.43, 0.5, step, top) == 0.25  # cleared: step down
    assert quantize_level(3.0, 0.5, step, top) == 1.0  # capped
    assert quantize_level(float("nan"), 0.5, step, top) == 0.0


def test_bars_per_day():
    assert bars_per_day("1h") == 24 and bars_per_day("4h") == 6 and bars_per_day("1d") == 1


def test_donchian_state_hysteresis():
    c = pd.Series([10, 10, 10, 11, 12, 11, 10.5, 10.4, 9, 9.5, 10, 12.5], dtype=float)
    st = donchian_state(c, 3, 2)
    assert st.iloc[:3].isna().all()  # warming up (needs 3 previous closes)
    # i=3: 11 > 3-bar high 10 -> on; i=5: 11 is no new high but not below the 2-bar low
    # (11) -> stays on; i=6: 10.5 < 11 -> off; i=9,10: above the 2-bar low but no new
    # 3-bar high -> stays off; i=11: 12.5 > 10 -> on again
    assert list(st.iloc[3:].astype(int)) == [1, 1, 1, 0, 0, 0, 0, 0, 1]


def test_donchian_state_trailing_window_matches_full_history():
    c = pd.Series(uptrend(3000, "4h", seed=3)) * pd.Series(np.exp(0.2 * np.sin(np.arange(3000) / 150)))
    full = donchian_state(c, 120, 60)
    part = donchian_state(c.iloc[-900:], 120, 60)
    assert part.iloc[-1] == full.iloc[-1]
    assert (part.iloc[-400:] == full.iloc[-400:]).all()


# ----------------------------------------------------------------------------- causality
def _causal_frames(cls) -> dict[str, pd.DataFrame]:
    tf = cls.default_timeframe
    if cls is DipBuy:
        a = bars(uptrend_with_dips(2000, seed=1), tf, seed=1)
        b = bars(uptrend_with_dips(1500, seed=2), tf, seed=2)
    else:
        a = bars(crash(500, 30, 300, tf, seed=1), tf, seed=1)
        b = bars(uptrend(600, tf, seed=2), tf, seed=2)
    b.index = a.index[-len(b) :]
    return align_frames({SYM: a, SYM2: b})


@pytest.mark.parametrize("cls", ALL)
def test_prepare_is_causal(cls):
    frames = _causal_frames(cls)
    check_prepare_causal(cls(symbols=[SYM]), {SYM: frames[SYM]})
    check_prepare_causal(cls(symbols=[SYM, SYM2]), frames)  # one symbol with leading NaNs


@pytest.mark.parametrize("cls", ALL)
def test_live_trailing_window_reproduces_signals(cls):
    """The live runner re-runs prepare on the last max(3*warmup, 500) bars: the newest
    row must match the full-history computation."""
    strat = cls(symbols=[SYM])
    df = _causal_frames(cls)[SYM]
    keep = max(3 * strat.warmup_bars, 500)
    assert keep < len(df)
    full = strat.prepare({SYM: df.copy()})[SYM].iloc[-1]
    part = strat.prepare({SYM: df.iloc[-keep:].copy()})[SYM].iloc[-1]
    for col in full.index:
        if pd.isna(full[col]) and pd.isna(part[col]):
            continue
        assert np.isclose(float(full[col]), float(part[col]), rtol=1e-6), col


# ----------------------------------------------------------------------------- state hygiene
@pytest.mark.parametrize("cls", ALL)
def test_state_is_strict_json(cls):
    """State must survive a strict JSON round trip (no NaN, numpy or Timestamp values)."""
    strat = cls(symbols=[SYM])
    tf = cls.default_timeframe
    closes = uptrend_with_dips(2000, seed=3) if cls is DipBuy else crash(500, 30, 300, tf, seed=3)
    orig = strat.on_bar

    def checked(ctx):
        sig = orig(ctx)
        dumped = json.dumps(ctx.state, allow_nan=False)
        assert json.loads(dumped) == ctx.state
        return sig

    strat.on_bar = checked  # type: ignore[method-assign]
    run(strat, {SYM: bars(closes, tf, seed=3)})


# ----------------------------------------------------------------------------- trend sleeves
@pytest.mark.parametrize("cls", TRENDS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_trend_long_in_uptrend(cls, seed):
    tf = cls.default_timeframe
    strat = cls(symbols=[SYM])
    res = run(strat, {SYM: bars(uptrend(900, tf, seed), tf, seed)})
    w = res[f"w_{SYM}"].iloc[strat.warmup_bars + 50 :]
    assert (w > 1e-9).mean() > 0.6
    assert res["equity"].iloc[-1] > res["equity"].iloc[0] * 1.2


@pytest.mark.parametrize("cls", TRENDS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_trend_flat_in_downtrend(cls, seed):
    tf = cls.default_timeframe
    strat = cls(symbols=[SYM])
    res = run(strat, {SYM: bars(downtrend(900, tf, seed), tf, seed)})
    w = res[f"w_{SYM}"].iloc[strat.warmup_bars :]
    assert (w > 1e-9).mean() < 0.1
    # buy & hold loses > 90% on these paths; a few failed bear-rally breakouts cost little
    assert res["equity"].iloc[-1] > 0.85 * res["equity"].iloc[0]


@pytest.mark.parametrize("cls", TRENDS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_trend_limits_crash_drawdown(cls, seed):
    tf = cls.default_timeframe
    closes = crash(500, 30, 300, tf, seed)
    res = run(cls(symbols=[SYM]), {SYM: bars(closes, tf, seed)})
    assert max_drawdown(res["equity"]) < 0.5 * max_drawdown(closes)


@pytest.mark.parametrize("cls", TRENDS)
def test_trend_exposure_builds_in_quarters_and_is_capped(cls):
    tf = cls.default_timeframe
    strat = cls(symbols=[SYM], params={"max_weight": 0.8})
    sideways = 100.0 * np.exp(_gbm_log(400, 0.0, 0.002 if tf == "4h" else 0.005, 4))
    df = bars(np.concatenate([sideways, sideways[-1] * uptrend(700, tf, 4) / 100.0]), tf, 4)
    frac = strat.prepare({SYM: df.copy()})[SYM]["te_frac"].dropna()
    assert set(np.unique(frac)) <= {0.0, 0.25, 0.5, 0.75, 1.0}
    first_full = frac[frac == 1.0].index[0]
    assert frac[:first_full].isin([0.25, 0.5, 0.75]).any()  # faster speeds confirm first
    res = run(strat, {SYM: df})
    w = res[f"w_{SYM}"]
    assert w.max() <= 0.8 * 1.3  # cap; drift above target is trimmed at +20% (+1 bar)
    sizes = res["note"].str.extract(r"(?:entry|size)=([\d.]+)")[0].dropna().astype(float)
    assert len(sizes) >= 2
    assert set(sizes) <= {0.25, 0.5, 0.75, 0.8}  # 0.25 steps, capped at max_weight


@pytest.mark.parametrize("cls", TRENDS)
def test_trend_no_immediate_reentry_after_stop(cls):
    tf = cls.default_timeframe
    strat = cls(symbols=[SYM], params={"atr_mult": 3.0, "cooldown": 5})
    res = run(strat, {SYM: bars(crash(500, 30, 300, tf, 0), tf, 0)})
    w = res[f"w_{SYM}"].to_numpy()
    stop_bars = np.flatnonzero(res["stopped"].to_numpy() != "")
    assert len(stop_bars) > 0
    for i in stop_bars:
        assert np.all(w[i : i + 5] <= 1e-9), "re-entered during the post-stop cool-down"


def test_trend_without_stop_emits_no_stops():
    tf = "4h"
    strat = TrendFast(symbols=[SYM], params={"atr_mult": 0.0})
    frames = {SYM: bars(uptrend(900, tf, 1), tf, 1)}
    orig = strat.on_bar
    seen = []

    def spy(ctx):
        sig = orig(ctx)
        seen.append(dict(sig.stops))
        return sig

    strat.on_bar = spy  # type: ignore[method-assign]
    res = run(strat, frames)
    assert (res[f"w_{SYM}"] > 1e-9).any()
    assert all(not s for s in seen)


# ----------------------------------------------------------------------------- dip_buy
def test_dip_buy_no_trades_in_downtrend():
    res = run(DipBuy(symbols=[SYM]), {SYM: bars(downtrend(2400, "4h", 7), "4h", 7)})
    assert (res[f"w_{SYM}"] <= 1e-12).all()
    assert res["equity"].iloc[-1] == pytest.approx(res["equity"].iloc[0])


@pytest.mark.parametrize("seed", [7, 8])
def test_dip_buy_trades_dips_in_uptrend(seed):
    res = run(DipBuy(symbols=[SYM]), {SYM: bars(uptrend_with_dips(seed=seed), "4h", seed)})
    w = res[f"w_{SYM}"]
    assert entries(w) >= 5
    assert res["note"].str.contains("reverted").any()
    assert w.max() <= 1.0 + 1e-9
    assert (w > 1e-9).mean() < 0.25  # mostly in cash
    assert res["equity"].iloc[-1] > res["equity"].iloc[0]


def test_dip_buy_ladder_scales_in():
    strat = DipBuy(symbols=[SYM], params={"max_weight": 1.0})
    res = run(strat, {SYM: bars(uptrend_with_dips(seed=7, depth=0.12), "4h", 7)})
    notes = res["note"]
    w = res[f"w_{SYM}"]
    first = w[notes.str.contains(r":entry->1")]
    assert len(first) > 0 and ((first > 0.3) & (first < 0.37)).all()  # one third
    adds = notes.str.extract(r":add->(\d)")[0].dropna().astype(int)
    assert len(adds) > 0 and adds.max() >= 2
    assert (w[notes.str.contains(r":add->3")] > 0.9).all()


def test_dip_buy_regime_filter_blocks_entries():
    """Same dips, but with a regime SMA so long it never warms up -> no trades at all."""
    closes = uptrend_with_dips(seed=7)
    res = run(DipBuy(symbols=[SYM], params={"regime_days": 1000}), {SYM: bars(closes, "4h", 7)})
    assert (res[f"w_{SYM}"] <= 1e-12).all()


def test_dip_buy_time_exit_disarms_until_reversion():
    strat = DipBuy(symbols=[SYM], params={"max_hold": 2})
    res = run(strat, {SYM: bars(uptrend_with_dips(seed=8, depth=0.12), "4h", 8)})
    notes = res["note"].tolist()
    w = res[f"w_{SYM}"].to_numpy()
    z = strat.prepare({SYM: bars(uptrend_with_dips(seed=8, depth=0.12), "4h", 8)})[SYM]["db_z"].to_numpy()
    times = [i for i, n in enumerate(notes) if ":time" in n]
    assert times
    for i in times:
        j = i + 1
        while j < len(w) and not z[j] >= 0.0:
            assert w[j] <= 1e-9, "re-bought the same dip after a time exit"
            j += 1


def test_dip_buy_two_symbols_never_exceed_the_sleeve():
    a = bars(uptrend_with_dips(seed=7, depth=0.12), "4h", 7)
    b = bars(uptrend_with_dips(seed=7, depth=0.12) * 30.0, "4h", 9)  # same dips, both at once
    strat = DipBuy(symbols=[SYM, SYM2], params={"max_weight": 1.0})
    res = run(strat, {SYM: a, SYM2: b})
    tot = res[f"w_{SYM}"] + res[f"w_{SYM2}"]
    assert tot.max() <= 1.0 + 1e-6
    assert (res[f"w_{SYM}"] > 1e-9).any()


# ----------------------------------------------------------------------------- multi-symbol
def _multi_frames(cls) -> dict[str, pd.DataFrame]:
    tf = cls.default_timeframe
    if cls is DipBuy:
        a = bars(uptrend_with_dips(2600, seed=5), tf, seed=5)
        b = bars(uptrend_with_dips(1800, seed=6), tf, seed=6)
    else:
        a = bars(uptrend(900, tf, 5), tf, seed=5)
        b = bars(uptrend(600, tf, 6), tf, seed=6)
    b.index = a.index[-len(b) :]  # listed later
    return {SYM: a, SYM2: b}


@pytest.mark.parametrize("cls", ALL)
def test_multi_symbol_with_late_listing(cls):
    frames = _multi_frames(cls)
    strat = cls(symbols=[SYM, SYM2])
    res = run(strat, frames)
    w1, w2 = res[f"w_{SYM}"], res[f"w_{SYM2}"]
    assert ((w1 + w2) <= 1.0 + 1e-9).all()
    late = frames[SYM2].index[0]
    assert (w2[res.index < late] == 0.0).all()  # never trades before it is listed
    assert (w1 > 1e-9).any() and (w2 > 1e-9).any()
    # per-symbol cap of 1/N (overweight drift is trimmed at +20%; allow one bar of drift)
    assert w1.max() <= 0.5 * 1.3 and w2.max() <= 0.5 * 1.3
