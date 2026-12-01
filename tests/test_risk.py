"""Tests for the shared RiskManager (unit) and its application inside the backtester."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from coinbot.backtest.engine import run_portfolio, run_single
from coinbot.backtest.synthetic import ohlcv_from_closes
from coinbot.config import BotConfig, CostConfig, RiskConfig, StrategySpec
from coinbot.core.types import Side, Style
from coinbot.portfolio.sleeve import Sleeve
from coinbot.risk.manager import RiskActionType, RiskManager
from coinbot.strategies.base import Signal, Strategy

BTC = "btc_jpy"
T0 = pd.Timestamp("2024-01-01 00:00", tz="UTC")
H = pd.Timedelta(hours=1)


def _cfg(**kw) -> RiskConfig:
    base = dict(
        max_portfolio_drawdown=0.0,
        conservative_sleeve_max_drawdown=0.0,
        aggressive_sleeve_max_drawdown=0.0,
        daily_loss_limit=0.0,
        sleeve_pause_hours=72.0,
    )
    base.update(kw)
    return RiskConfig(**base)


def _long_sleeve(sid: str, style: Style, capital: float, price: float = 100_000.0) -> Sleeve:
    sl = Sleeve(sid, style, capital, [BTC])
    sl.apply_fill(BTC, Side.BUY, capital / price, price, 0.0)
    return sl


def _types(actions):
    return [a.type for a in actions]


# ----------------------------------------------------------------------------- unit
def test_sleeve_pause_blocks_buys_then_resumes_with_reset_peak():
    rm = RiskManager(_cfg(conservative_sleeve_max_drawdown=0.15, aggressive_sleeve_max_drawdown=0.35))
    c = _long_sleeve("c", Style.CONSERVATIVE, 100_000)
    a = _long_sleeve("a", Style.AGGRESSIVE, 100_000)
    sleeves = {"c": c, "a": a}
    assert rm.on_mark(sleeves, {BTC: 100_000}, T0) == []
    acts = rm.on_mark(sleeves, {BTC: 80_000}, T0 + H)  # -20%: conservative trips, aggressive not
    assert _types(acts) == [RiskActionType.PAUSE_SLEEVE] and acts[0].sleeve_id == "c"
    assert acts[0].until == T0 + H + pd.Timedelta(hours=72) == c.paused_until
    assert a.paused_until is None
    now = T0 + 2 * H
    assert not rm.is_buy_allowed(c, now) and rm.is_buy_allowed(a, now)
    assert rm.filter_deltas(c, {BTC: 0.1}, now) == {}
    assert rm.filter_deltas(c, {BTC: -0.1}, now) == {BTC: -0.1}  # sells never blocked
    c.apply_fill(BTC, Side.SELL, c.qty(BTC), 80_000, 0.0)  # caller flattens
    assert rm.on_mark(sleeves, {BTC: 70_000}, T0 + 50 * H) == []  # still paused, no re-trigger
    acts = rm.on_mark(sleeves, {BTC: 70_000}, T0 + 73 * H)
    assert _types(acts) == [RiskActionType.RESUME_SLEEVE]
    assert c.paused_until is None and c.peak_equity == pytest.approx(80_000)
    assert rm.is_buy_allowed(c, T0 + 73 * H)


def test_kill_switch_halts_everything_until_reset():
    rm = RiskManager(_cfg(max_portfolio_drawdown=0.30, conservative_sleeve_max_drawdown=0.15))
    sleeves = {"c": _long_sleeve("c", Style.CONSERVATIVE, 100_000), "a": _long_sleeve("a", Style.AGGRESSIVE, 100_000)}
    rm.on_mark(sleeves, {BTC: 100_000}, T0)
    acts = rm.on_mark(sleeves, {BTC: 65_000}, T0 + H)
    assert _types(acts) == [RiskActionType.KILL_SWITCH]  # kill pre-empts sleeve pauses
    assert rm.killed and all(s.halted for s in sleeves.values())
    far = T0 + pd.Timedelta(days=30)
    assert not any(rm.is_buy_allowed(s, far) for s in sleeves.values())
    assert rm.filter_deltas(sleeves["a"], {BTC: 1.0}, far) == {}
    assert rm.on_mark(sleeves, {BTC: 30_000}, far) == []  # nothing more while killed
    rm.reset_halt(sleeves, {BTC: 30_000})
    assert not rm.killed and not any(s.halted for s in sleeves.values())
    assert rm.portfolio_peak == pytest.approx(60_000)
    assert rm.is_buy_allowed(sleeves["c"], far)
    assert rm.on_mark(sleeves, {BTC: 30_000}, far + H) == []


def test_reset_halt_without_prices_rebases_on_next_mark():
    rm = RiskManager(_cfg(max_portfolio_drawdown=0.30))
    sleeves = {"c": _long_sleeve("c", Style.CONSERVATIVE, 100_000)}
    rm.on_mark(sleeves, {BTC: 100_000}, T0)
    rm.on_mark(sleeves, {BTC: 50_000}, T0 + H)
    assert rm.killed
    rm.reset_halt(sleeves)
    assert rm.on_mark(sleeves, {BTC: 50_000}, T0 + 2 * H) == []
    assert rm.portfolio_peak == pytest.approx(50_000) and sleeves["c"].peak_equity == pytest.approx(50_000)


def test_daily_limit_blocks_buys_not_sells_and_resets_next_utc_day():
    rm = RiskManager(_cfg(daily_loss_limit=0.08))
    sl = _long_sleeve("c", Style.CONSERVATIVE, 100_000)
    sleeves = {"c": sl}
    rm.on_mark(sleeves, {BTC: 100_000}, T0 + 1 * H)  # first mark of the day sets the day start
    assert rm.on_mark(sleeves, {BTC: 95_000}, T0 + 2 * H) == []
    acts = rm.on_mark(sleeves, {BTC: 91_000}, T0 + 3 * H)
    assert _types(acts) == [RiskActionType.DAILY_LIMIT]
    assert rm.on_mark(sleeves, {BTC: 85_000}, T0 + 4 * H) == []  # only reported once per day
    late = T0 + 23 * H + pd.Timedelta(minutes=59)
    assert not rm.is_buy_allowed(sl, late)
    assert rm.filter_deltas(sl, {BTC: 0.5}, late) == {}
    assert rm.filter_deltas(sl, {BTC: -0.5}, late) == {BTC: -0.5}
    next_day = T0 + 24 * H
    assert rm.is_buy_allowed(sl, next_day)
    rm.on_mark(sleeves, {BTC: 85_000}, next_day)
    assert rm.day_start_equity == pytest.approx(85_000)


def test_state_roundtrips_through_json():
    rm = RiskManager(_cfg(daily_loss_limit=0.05, max_portfolio_drawdown=0.2))
    sleeves = {"c": _long_sleeve("c", Style.CONSERVATIVE, 100_000)}
    rm.on_mark(sleeves, {BTC: 100_000}, T0)
    rm.on_mark(sleeves, {BTC: 70_000}, T0 + H)
    d = json.loads(json.dumps(rm.to_dict()))
    rm2 = RiskManager.from_dict(d, rm.cfg)
    assert rm2.to_dict() == rm.to_dict()
    assert rm2.killed and rm2.portfolio_peak == 100_000
    assert rm2.daily_limit_active(T0 + 2 * H) == rm.daily_limit_active(T0 + 2 * H)
    # sleeves carry their own risk flags
    s2 = Sleeve.from_dict(json.loads(json.dumps(sleeves["c"].to_dict())))
    assert s2.halted


def test_symbol_exposure_cap_scales_buys():
    rm = RiskManager(_cfg(max_symbol_exposure=0.5))
    a = Sleeve("a", Style.CONSERVATIVE, 100_000, [BTC])
    a.apply_fill(BTC, Side.BUY, 0.6, 100_000, 0.0)  # 60k of BTC
    b = Sleeve("b", Style.AGGRESSIVE, 100_000, [BTC])
    sleeves = {"a": a, "b": b}
    out = rm.filter_deltas(b, {BTC: 1.0}, T0, prices={BTC: 100_000}, sleeves=sleeves)
    assert out[BTC] == pytest.approx(0.4)  # cap 100k total -> 40k room
    out = rm.filter_deltas(b, {BTC: 1.0}, T0, prices={BTC: 100_000}, sleeves=sleeves, pending_buys={BTC: 0.4})
    assert out == {}


def test_check_order_limits():
    rm = RiskManager(RiskConfig(max_order_jpy=100_000, max_price_deviation=0.02))
    assert rm.check_order(Side.BUY, 0.01, 5_000_000, 5_000_000) is None
    assert "max_order_jpy" in rm.check_order(Side.BUY, 0.1, 5_000_000, 5_000_000)
    assert "deviates" in rm.check_order("sell", 0.01, 5_200_000, 5_000_000)


# ----------------------------------------------------------------------------- engine integration
class AlwaysLong(Strategy):
    name = "t_always_long"
    default_params = {}

    @property
    def warmup_bars(self) -> int:
        return 1

    def on_bar(self, ctx):
        return Signal(weights={s: 1.0 / len(self.symbols) for s in self.symbols})


class AlwaysLongAggr(AlwaysLong):
    name = "t_always_long_aggr"
    style = Style.AGGRESSIVE


class Schedule(Strategy):
    name = "t_schedule_r"
    default_params = {"schedule": {}}

    @property
    def warmup_bars(self) -> int:
        return 1

    def on_bar(self, ctx):
        w = self.params["schedule"].get(ctx.i)
        return Signal.hold() if w is None else Signal(weights=dict(w))


def _path(levels: list[tuple[int, float]], n: int) -> dict:
    closes = np.empty(n)
    cur = 0
    for i in range(n):
        while cur + 1 < len(levels) and i >= levels[cur + 1][0]:
            cur += 1
        closes[i] = levels[cur][1]
    return {BTC: ohlcv_from_closes(closes)}


def test_engine_sleeve_pause_flattens_blocks_and_resumes():
    frames = _path([(0, 100.0), (10, 80.0)], 150)
    idx = frames[BTC].index
    risk = _cfg(conservative_sleeve_max_drawdown=0.15, sleeve_pause_hours=72)
    res = run_single(AlwaysLong([BTC]), frames, costs=CostConfig(slippage_bps=0.0), risk=risk)
    sr = res.sleeves["t_always_long"]
    fills = [(f.time, f.side, f.reason) for f in sr.fills]
    assert fills[0] == (idx[1], Side.BUY, "signal")
    assert fills[1] == (idx[11], Side.SELL, "risk")  # paused at bar 10's close, flattened at next open
    # strategy keeps asking for 100% but buys are blocked for 72h; it re-enters right after
    assert fills[2] == (idx[10] + pd.Timedelta(hours=73), Side.BUY, "signal")
    assert len(fills) == 3
    assert any("PAUSE" in e for e in res.events) and any("RESUME" in e for e in res.events)
    assert sr.sleeve.paused_until is None
    assert sr.sleeve.peak_equity == pytest.approx(sr.equity.iloc[-1])  # peak was reset at resume


def test_engine_kill_switch_flattens_and_halts_all_sleeves():
    frames = _path([(0, 100.0), (10, 60.0), (40, 120.0)], 120)
    idx = frames[BTC].index
    specs = [
        StrategySpec(id="c", name="t_always_long", style=Style.CONSERVATIVE, symbols=[BTC]),
        StrategySpec(id="a", name="t_always_long_aggr", style=Style.AGGRESSIVE, symbols=[BTC], timeframe="4h"),
    ]
    cfg = BotConfig(
        capital_jpy=1_000_000,
        strategies=specs,
        costs=CostConfig(slippage_bps=0.0),
        risk=_cfg(max_portfolio_drawdown=0.30, conservative_sleeve_max_drawdown=0.15, aggressive_sleeve_max_drawdown=0.35),
    )
    res = run_portfolio(cfg, frames, strategies={"c": AlwaysLong([BTC]), "a": AlwaysLongAggr([BTC], timeframe="4h")})
    assert sum("KILL SWITCH" in e for e in res.events) == 1
    for sid, sr in res.sleeves.items():
        risk_fills = [f for f in sr.fills if f.reason == "risk"]
        assert len(risk_fills) == 1 and risk_fills[0].time == idx[11]
        assert all(f.time <= idx[11] for f in sr.fills)  # never buys again, even when price doubles
        assert sr.sleeve.halted and sr.sleeve.cash > 0
    assert res.risk_state["killed"] is True
    assert res.equity.iloc[-1] == pytest.approx(res.equity.loc[idx[11] + H])


def test_engine_daily_limit_blocks_buys_not_sells_until_next_day():
    frames = _path([(0, 100.0), (5, 85.0)], 60)
    idx = frames[BTC].index
    schedule = {0: {BTC: 1.0}, 6: {}, 8: {BTC: 1.0}, 30: {BTC: 1.0}}
    res = run_single(
        Schedule([BTC], params={"schedule": schedule}),
        frames,
        costs=CostConfig(slippage_bps=0.0),
        risk=_cfg(daily_loss_limit=0.08),
    )
    fills = [(f.time, f.side) for f in res.sleeves["t_schedule_r"].fills]
    assert fills == [(idx[1], Side.BUY), (idx[7], Side.SELL), (idx[31], Side.BUY)]
    assert sum("DAILY LIMIT" in e for e in res.events) == 1
