"""Tests for the portfolio backtest engine, reporting and optimiser."""

from __future__ import annotations

import json
import math
import time

import numpy as np
import pandas as pd
import pytest

from coinbot.backtest.engine import run_portfolio, run_single
from coinbot.backtest.optimize import grid_search, walk_forward
from coinbot.backtest.report import summary_table, write_html_report
from coinbot.backtest.synthetic import ohlcv_from_closes, synthetic_universe
from coinbot.config import BotConfig, CostConfig, StrategySpec
from coinbot.core.types import Side, Style
from coinbot.strategies.base import Signal, Strategy

BTC, ETH, XRP = "btc_jpy", "eth_jpy", "xrp_jpy"


# ----------------------------------------------------------------------------- toy strategies
class BuyHold(Strategy):
    name = "t_buyhold"
    default_params = {}

    @property
    def warmup_bars(self) -> int:
        return 1

    def on_bar(self, ctx):
        n = len(self.symbols)
        w = {s: 1.0 / n for s in self.symbols if not math.isnan(ctx.price(s))}
        return Signal(weights=w, note="hold")


class Schedule(Strategy):
    """Emits ``schedule[i]`` weights at tf bar i (hold otherwise) and constant stops.
    Records every on_bar call for inspection."""

    name = "t_schedule"
    default_params = {"schedule": {}, "stops": {}, "warmup": 1}

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.calls: list[dict] = []

    @property
    def warmup_bars(self) -> int:
        return self.params["warmup"]

    def on_bar(self, ctx):
        self.calls.append(
            {
                "i": ctx.i,
                "time": ctx.time,
                "price": {s: ctx.price(s) for s in self.symbols},
                "weights": dict(ctx.weights),
                "stopped": set(ctx.stopped),
            }
        )
        stops = dict(self.params["stops"])
        w = self.params["schedule"].get(ctx.i)
        if w is None:
            return Signal.hold(stops=stops)
        return Signal(weights=dict(w), stops=stops, note=f"i={ctx.i}")


class RandomWeights(Strategy):
    name = "t_random"
    default_params = {"seed": 0}

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.rng = np.random.default_rng(self.params["seed"])

    @property
    def warmup_bars(self) -> int:
        return 1

    def on_bar(self, ctx):
        live = [s for s in self.symbols if not math.isnan(ctx.price(s))]
        if not live:
            return Signal.flat()
        w = self.rng.dirichlet(np.ones(len(live) + 1))[: len(live)]  # + a cash slot
        stops = {s: ctx.price(s) * 0.99 for s in live}
        return Signal(weights=dict(zip(live, w.tolist())), stops=stops)


class MACross(Strategy):
    name = "t_macross"
    default_params = {"fast": 10, "slow": 50}

    @property
    def warmup_bars(self) -> int:
        return self.params["slow"]

    def prepare(self, frames):
        for df in frames.values():
            df["f"] = df["close"].rolling(self.params["fast"]).mean()
            df["s"] = df["close"].rolling(self.params["slow"]).mean()
        return frames

    def on_bar(self, ctx):
        w = {}
        for s in self.symbols:
            f, sl = ctx.value(s, "f"), ctx.value(s, "s")
            if f == f and sl == sl and f > sl:
                w[s] = 1.0 / len(self.symbols)
        return Signal(weights=w)


def _costs(fee=0.001, slip_bps=10.0):
    return CostConfig(taker_fee=fee, slippage_bps=slip_bps)


# ----------------------------------------------------------------------------- core semantics
def test_buy_and_hold_reproduces_price_return_minus_entry_costs():
    frames = synthetic_universe([BTC], periods=600, seed=3)
    df = frames[BTC]
    fee, slip = 0.001, 0.001
    res = run_single(BuyHold([BTC]), frames, capital=1_000_000, costs=_costs(fee, 10.0))
    sr = res.sleeves["t_buyhold"]
    assert len(sr.fills) == 1  # one entry, never rebalanced
    f = sr.fills[0]
    assert f.side == Side.BUY and f.time == df.index[1]  # signal at close of bar 0 -> open of bar 1
    expected = 1_000_000 * df["close"].iloc[-1] / df["open"].iloc[1] / ((1 + slip) * (1 + fee))
    assert res.equity.iloc[-1] == pytest.approx(expected, rel=1e-8)
    assert res.equity.iloc[0] == 1_000_000
    assert res.equity.index[0] == df.index[0]
    assert res.equity.index[-1] == df.index[-1] + pd.Timedelta(hours=1)
    # benchmark is cost free and starts at the first open
    assert res.benchmarks[BTC].iloc[-1] == pytest.approx(1_000_000 * df["close"].iloc[-1] / df["open"].iloc[0])


def test_signal_at_close_fills_at_next_open_no_lookahead():
    closes = np.linspace(100, 130, 40)
    opens = closes * 1.01  # opens deliberately differ from the previous close
    opens[0] = closes[0]
    frames = {BTC: ohlcv_from_closes(closes, opens=opens, highs=np.maximum(opens, closes) * 1.001, lows=np.minimum(opens, closes) * 0.999)}
    idx = frames[BTC].index
    strat = Schedule([BTC], params={"schedule": {10: {BTC: 1.0}, 20: {}}})
    res = run_single(strat, frames, costs=_costs(0.0, 10.0))
    fills = res.sleeves["t_schedule"].fills
    assert [f.side for f in fills] == [Side.BUY, Side.SELL]
    assert fills[0].time == idx[11] and fills[0].price == pytest.approx(opens[11] * 1.001)
    assert fills[1].time == idx[21] and fills[1].price == pytest.approx(opens[21] * 0.999)
    assert fills[0].reason == "signal" and getattr(fills[0], "note") == "i=10"
    # the strategy saw the bar-10 close (not anything later) when it decided
    assert strat.calls[10]["price"][BTC] == closes[10]
    # weights recorded: flat through bar 10's close, long from bar 11's close
    w = res.sleeves["t_schedule"].weights[BTC]
    assert w.loc[idx[10] + pd.Timedelta(hours=1)] == 0.0
    assert w.loc[idx[11] + pd.Timedelta(hours=1)] > 0.99


def _stop_frames(gap: bool):
    n = 12
    closes = np.full(n, 100.0)
    opens = np.full(n, 100.0)
    lows = np.full(n, 99.5)
    highs = np.full(n, 100.5)
    if gap:
        opens[5], lows[5], closes[5] = 90.0, 89.0, 91.0
    else:
        opens[5], lows[5], closes[5] = 100.0, 94.0, 96.0
    closes[6:] = closes[5]
    opens[6:] = closes[5]
    lows[6:] = closes[5] - 0.5
    highs[6:] = closes[5] + 0.5
    return {BTC: ohlcv_from_closes(closes, opens=opens, highs=highs, lows=lows)}


@pytest.mark.parametrize("gap", [False, True])
def test_stop_fills_at_stop_or_gap_open_with_slippage(gap):
    frames = _stop_frames(gap)
    idx = frames[BTC].index
    strat = Schedule([BTC], params={"schedule": {2: {BTC: 1.0}}, "stops": {BTC: 95.0}})
    res = run_single(strat, frames, costs=_costs(0.0, 10.0))
    fills = res.sleeves["t_schedule"].fills
    assert [f.side for f in fills] == [Side.BUY, Side.SELL]
    stop_fill = fills[1]
    assert stop_fill.reason == "stop" and stop_fill.time == idx[5]
    expected = (90.0 if gap else 95.0) * 0.999
    assert stop_fill.price == pytest.approx(expected)
    # reported to the strategy exactly once, on the next on_bar (bar 5's close)
    assert strat.calls[5]["stopped"] == {BTC}
    assert strat.calls[6]["stopped"] == set()
    assert res.sleeves["t_schedule"].sleeve.stats.stops_hit == 1


def test_stop_not_active_before_position_and_removed_after_exit():
    frames = _stop_frames(False)
    # stop is emitted from bar 0 but the position only exists from bar 3 -> bar 1/2 lows are irrelevant
    strat = Schedule([BTC], params={"schedule": {2: {BTC: 1.0}, 3: {}}, "stops": {BTC: 99.9}})
    res = run_single(strat, frames, costs=_costs(0.0, 0.0))
    fills = res.sleeves["t_schedule"].fills
    # bought at bar 3 open; bar 3's low (99.5) hits the 99.9 stop -> stopped intrabar, the
    # signal exit queued at bar 3's close then has nothing to sell
    assert [(f.side, f.reason) for f in fills] == [(Side.BUY, "signal"), (Side.SELL, "stop")]
    assert fills[1].price == pytest.approx(99.9)


@pytest.mark.parametrize("tf,hours", [("4h", 4), ("1d", 24)])
def test_higher_timeframes_evaluated_once_per_bar_at_right_base_bar(tf, hours):
    # 1h data from 01:00 (partial first tf bar) to 13:00 on day 6 (incomplete last 1d bar)
    idx = pd.date_range("2024-01-01 01:00", "2024-01-06 12:00", freq="h", tz="UTC", name="time")
    closes = 100 + np.arange(len(idx)) * 0.1
    df = ohlcv_from_closes(closes, start=str(idx[0]))
    frames = {BTC: df}
    strat = Schedule([BTC], timeframe=tf, params={"schedule": {2: {BTC: 1.0}}})
    res = run_single(strat, frames, costs=_costs(0.0, 0.0))
    times = [c["time"] for c in strat.calls]
    assert len(times) == len(set(times))  # exactly once per tf bar
    assert all(b - a == pd.Timedelta(hours=hours) for a, b in zip(times, times[1:]))
    last_close = idx[-1] + pd.Timedelta(hours=1)
    # every complete tf bar evaluated, the incomplete trailing one not
    assert times[-1] + pd.Timedelta(hours=hours) <= last_close
    assert times[-1] + 2 * pd.Timedelta(hours=hours) > last_close
    # ctx.price is the close of the last 1h bar inside the tf bar
    for c in strat.calls:
        last_1h = c["time"] + pd.Timedelta(hours=hours - 1)
        if last_1h in df.index:
            assert c["price"][BTC] == df.loc[last_1h, "close"]
    # signal at tf bar 2 -> filled at the first 1h open after that bar closes
    fill = res.sleeves["t_schedule"].fills[0]
    assert fill.time == strat.calls[2]["time"] + pd.Timedelta(hours=hours)
    assert fill.price == df.loc[fill.time, "open"]


def test_tf_bar_closing_exactly_at_start_is_evaluated_and_trades_at_start():
    frames = synthetic_universe([BTC], periods=24 * 10, seed=1)
    start = pd.Timestamp("2020-01-05", tz="UTC")
    strat = BuyHold([BTC], timeframe="1d")
    res = run_single(strat, frames, costs=_costs(), start=start)
    sr = res.sleeves["t_buyhold"]
    assert sr.fills[0].time == start  # the 01-04 daily bar closed at start
    assert res.equity.index[0] == start and res.equity.iloc[0] == 1_000_000


def test_warmup_data_before_start_not_traded_and_end_exclusive():
    frames = synthetic_universe([BTC], periods=24 * 20, seed=2)
    strat = MACross([BTC], params={"fast": 5, "slow": 30})
    start, end = "2020-01-08", "2020-01-15"
    res = run_single(strat, frames, start=start, end=end)
    fills = res.sleeves["t_macross"].fills
    assert all(pd.Timestamp(start, tz="UTC") <= f.time < pd.Timestamp(end, tz="UTC") for f in fills)
    assert res.equity.index[0] == pd.Timestamp(start, tz="UTC")
    assert res.equity.index[-1] == pd.Timestamp(end, tz="UTC")  # close of the last bar before end


def test_cash_never_negative_with_random_rebalancing():
    frames = synthetic_universe([BTC, ETH, XRP], periods=3000, seed=5, gap_prob=0.05, gap_sigma=0.03)
    strat = RandomWeights([BTC, ETH, XRP], params={"seed": 7})
    res = run_single(strat, frames, capital=500_000, costs=_costs(0.002, 25.0))
    sr = res.sleeves["t_random"]
    assert len(sr.fills) > 500
    cash = 500_000.0
    for f in sr.fills:  # execution order
        if f.side == Side.BUY:
            cash -= f.amount * f.price + f.fee_jpy
        else:
            cash += f.amount * f.price - f.fee_jpy
        assert cash >= -1e-6
    assert sr.sleeve.cash == pytest.approx(cash, rel=1e-9, abs=1e-6)
    assert (sr.equity > 0).all()
    assert any(f.reason == "stop" for f in sr.fills)


def test_late_listing_and_multi_sleeve_portfolio():
    frames = synthetic_universe([BTC, ETH], periods=24 * 30, seed=4, listings={ETH: "2020-01-10"}, missing="nan")
    specs = [
        StrategySpec(id="cons_bh", name="t_buyhold", style=Style.CONSERVATIVE, symbols=[BTC, ETH]),
        StrategySpec(id="aggr_4h", name="t_buyhold", style=Style.AGGRESSIVE, symbols=[BTC], timeframe="4h"),
    ]
    cfg = BotConfig(capital_jpy=1_000_000, strategies=specs, costs=_costs())
    strategies = {"cons_bh": BuyHold([BTC, ETH]), "aggr_4h": BuyHold([BTC], timeframe="4h")}
    res = run_portfolio(cfg, frames, strategies=strategies)
    assert set(res.sleeves) == {"cons_bh", "aggr_4h"}
    assert res.sleeves["cons_bh"].sleeve.initial_capital == 500_000
    eth_buys = [f for f in res.sleeves["cons_bh"].fills if f.symbol == ETH and f.side == Side.BUY]
    assert eth_buys and eth_buys[0].time >= pd.Timestamp("2020-01-10", tz="UTC")
    total = res.sleeves["cons_bh"].equity + res.sleeves["aggr_4h"].equity
    np.testing.assert_allclose(res.equity.to_numpy(), total.to_numpy())
    np.testing.assert_allclose(res.equity_by_style["aggressive"].to_numpy(), res.sleeves["aggr_4h"].equity.to_numpy())
    # ETH benchmark flat (= capital) until listing
    b = res.benchmarks[ETH]
    assert (b[b.index <= pd.Timestamp("2020-01-10", tz="UTC")] == 1_000_000).all()
    assert not res.sleeves["cons_bh"].weights.isna().any().any()
    assert set(res.metrics) >= {"cagr", "sharpe", "max_drawdown", "calmar", "turnover"}


def test_order_waits_for_symbol_bar():
    df = synthetic_universe([ETH], periods=48, seed=9)[ETH]
    missing_bar = df.index[11]
    frames = {ETH: df.drop(index=missing_bar), BTC: synthetic_universe([BTC], periods=48, seed=9)[BTC]}
    strat = Schedule([BTC, ETH], params={"schedule": {10: {ETH: 0.5, BTC: 0.5}}})
    res = run_single(strat, frames, costs=_costs(0.0, 0.0))
    by_sym = {f.symbol: f for f in res.sleeves["t_schedule"].fills}
    assert by_sym[BTC].time == df.index[11]
    assert by_sym[ETH].time == df.index[12]  # ETH had no 11:00 bar -> filled at its next open


def test_min_amounts_drop_small_orders():
    frames = synthetic_universe([BTC], periods=100, seed=1)
    res = run_single(BuyHold([BTC]), frames, capital=10_000, min_amounts={BTC: 0.01})  # 10k JPY < 0.01 BTC
    assert res.sleeves["t_buyhold"].fills == []


# ----------------------------------------------------------------------------- reporting
def test_summary_and_html_report(tmp_path):
    frames = synthetic_universe([BTC, ETH], periods=24 * 120, seed=11, regimes=True)
    specs = [
        StrategySpec(id="c1", name="t_macross", style=Style.CONSERVATIVE, symbols=[BTC], timeframe="4h"),
        StrategySpec(id="a1", name="t_macross", style=Style.AGGRESSIVE, symbols=[BTC, ETH]),
    ]
    cfg = BotConfig(capital_jpy=1_000_000, strategies=specs, costs=_costs())
    res = run_portfolio(
        cfg, frames, start="2020-01-10",
        strategies={"c1": MACross([BTC], "4h", {"fast": 5, "slow": 20}), "a1": MACross([BTC, ETH])},
    )
    txt = summary_table(res)
    for token in ("Portfolio", "Style: conservative", "c1", "a1", "B&H btc_jpy", "CAGR", "MaxDD"):
        assert token in txt
    out = write_html_report(res, tmp_path / "r" / "report.html")
    doc = out.read_text(encoding="utf-8")
    assert doc.startswith("<!doctype html>") and "<svg" in doc and "Monthly returns" in doc
    assert "http://" not in doc and "https://" not in doc  # self-contained


# ----------------------------------------------------------------------------- optimiser
def test_grid_search_and_walk_forward():
    frames = synthetic_universe([BTC], periods=24 * 200, seed=21, regimes=True)
    grid = {"fast": [5, 10, 20], "slow": [40, 80]}
    gs = grid_search(MACross, frames, grid, symbols=[BTC], timeframe="4h", start="2020-02-01", objective="sharpe")
    assert len(gs) == 6 and {"fast", "slow", "objective", "cagr", "combo"} <= set(gs.columns)
    obj = gs["objective"].dropna().to_numpy()
    assert (np.diff(obj) <= 1e-12).all()  # sorted best first

    wf = walk_forward(MACross, frames, grid, train_days=60, test_days=30, symbols=[BTC], timeframe="4h", objective="sharpe")
    assert len(wf.folds) >= 4
    assert {"param_fast", "param_slow", "train_objective", "test_return", "neighbor_ratio"} <= set(wf.folds.columns)
    assert wf.oos_equity.iloc[0] == 1_000_000
    assert wf.oos_equity.index.is_monotonic_increasing and not wf.oos_equity.index.has_duplicates
    # chained equity: total OOS return == product of fold returns
    prod = float(np.prod(1 + wf.folds["test_return"].to_numpy()))
    assert wf.oos_equity.iloc[-1] / 1_000_000 == pytest.approx(prod, rel=1e-9)
    st = wf.stability
    assert sum(st["param_counts"]["fast"].values()) == len(wf.folds)
    assert 0.0 <= st["positive_share_mean"] <= 1.0
    json.dumps({k: v for k, v in st.items() if k != "param_counts"})
    assert "Walk-forward" in wf.summary()


# ----------------------------------------------------------------------------- speed
def test_speed_44k_bars_three_sleeves():
    syms = [BTC, ETH, XRP]
    frames = synthetic_universe(syms, periods=44_000, seed=0, regimes=True)
    specs, strategies = [], {}
    for i, tf in enumerate(["1h", "4h", "1d"]):
        sid = f"s_{tf}"
        style = Style.CONSERVATIVE if i % 2 == 0 else Style.AGGRESSIVE
        specs.append(StrategySpec(id=sid, name="t_macross", style=style, symbols=syms, timeframe=tf))
        strategies[sid] = MACross(syms, tf, {"fast": 20, "slow": 100})
    cfg = BotConfig(capital_jpy=1_000_000, strategies=specs, costs=_costs())
    t0 = time.perf_counter()
    res = run_portfolio(cfg, frames, strategies=strategies)
    dt = time.perf_counter() - t0
    print(f"\n44k 1h bars x 3 sleeves (1h/4h/1d, 3 symbols): {dt:.2f}s, {len(res.fills)} fills")
    assert len(res.equity) == 44_001
    assert dt < 30.0


def test_min_order_jpy_drops_orders_worth_less_than_the_jpy_minimum():
    frames = synthetic_universe([BTC], periods=100, seed=1)
    too_big = run_single(BuyHold([BTC]), frames, capital=10_000, min_order_jpy={BTC: 20_000})
    assert too_big.sleeves["t_buyhold"].fills == []
    ok = run_single(BuyHold([BTC]), frames, capital=10_000, min_order_jpy={BTC: 5_000})
    assert len(ok.sleeves["t_buyhold"].fills) == 1
