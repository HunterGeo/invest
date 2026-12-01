"""Event-driven portfolio backtester that mirrors the live runner.

Model
-----
Every enabled strategy runs in its own :class:`~coinbot.portfolio.sleeve.Sleeve` with the
capital slice from :meth:`BotConfig.sleeve_capitals`. The simulation walks the 1h base
timeline (union of all symbols' 1h bars). At base bar ``k``:

a) **open** - pending orders queued at the previous close are filled: buys at
   ``open * (1 + slippage)``, sells at ``open * (1 - slippage)``, fee =
   ``costs.fee_for(symbol) * notional`` (JPY). Sells go first; buys are re-clamped to the
   sleeve's cash at the actual fill price so cash never goes negative. Orders for a
   symbol with no bar at ``k`` stay queued until its next bar. Sleeves are NOT netted
   against each other (each pays its own costs: conservative).
b) **intrabar** - active stops are checked against this 1h bar: gap-through fills at the
   open, otherwise at the stop, both with adverse slippage; the symbol is reported to the
   strategy via ``ctx.stopped`` on its next ``on_bar``.
c) **close** - all sleeves are marked at close prices (forward-filled for symbols with no
   bar), the :class:`~coinbot.risk.manager.RiskManager` runs, then every sleeve whose
   strategy-timeframe bar closed at this base bar is evaluated (``on_bar``) and its order
   deltas are queued for the next open.

A strategy bar ``j`` (open ``T``) is evaluated at the last base bar with open < ``T + tf``
(i.e. the base bar whose close is the tf bar's close; with data gaps, the last base bar
inside the tf bar), so each tf bar is evaluated exactly once and fills happen at the
first base open >= ``T + tf`` - the same moment the live runner would trade.

Time window: data before ``start`` is warm-up only (indicators see it, no ``on_bar``
calls, no equity). The engine marks the initial capital at ``start`` (all cash), then
evaluates tf bars that closed exactly at ``start`` (as a live bot started at ``start``
would), so the first fill can happen at the first base open >= ``start``. ``end`` is
exclusive: base bars opening at/after ``end`` are dropped before anything is computed.
``on_bar`` is also skipped while fewer than ``strategy.warmup_bars`` tf bars exist.

Equity is indexed by mark time: ``start`` (initial capital) and then each base bar's
close time (open + 1h).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from coinbot.backtest.metrics import compute_metrics, fills_to_frame
from coinbot.config import BotConfig, CostConfig, ExecutionConfig, RiskConfig, StrategySpec
from coinbot.core.timeframes import resample_ohlcv, tf_delta, tf_seconds
from coinbot.core.types import OHLCV_COLUMNS, Fill, Side, Style
from coinbot.portfolio.sleeve import EPS, Sleeve
from coinbot.risk.manager import RiskAction, RiskActionType, RiskManager, no_limits_config
from coinbot.strategies.base import BarContext, Signal, Strategy, align_frames, create_strategy, frames_to_arrays

BASE_TF = "1h"
HOUR = pd.Timedelta(hours=1)


@dataclass(frozen=True)
class NotedFill(Fill):
    """A :class:`Fill` that also carries the strategy's signal note (or stop/risk info)."""

    note: str = ""


@dataclass
class SleeveResult:
    sleeve_id: str
    strategy_name: str
    style: Style
    timeframe: str
    symbols: list[str]
    equity: pd.Series
    fills: list[Fill]
    weights: pd.DataFrame
    metrics: dict[str, float]
    sleeve: Sleeve
    capital: float = 0.0
    params: dict[str, Any] = field(default_factory=dict)

    def fills_frame(self) -> pd.DataFrame:
        return fills_to_frame(self.fills)


@dataclass
class PortfolioResult:
    equity: pd.Series
    equity_by_style: dict[str, pd.Series]
    sleeves: dict[str, SleeveResult]
    metrics: dict[str, float]
    benchmarks: dict[str, pd.Series]
    events: list[str]
    style_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    benchmark_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    risk_actions: list[RiskAction] = field(default_factory=list)
    risk_state: dict[str, Any] = field(default_factory=dict)
    capital: float = 0.0
    start: pd.Timestamp | None = None
    end: pd.Timestamp | None = None

    @property
    def fills(self) -> list[Fill]:
        out = [f for r in self.sleeves.values() for f in r.fills]
        out.sort(key=lambda f: pd.Timestamp(f.time))
        return out

    def fills_frame(self) -> pd.DataFrame:
        return fills_to_frame(self.fills)


# ----------------------------------------------------------------------------- internals
@dataclass
class _Order:
    delta: float  # +buy / -sell, base units
    reason: str  # "signal" | "risk"
    note: str = ""
    full_exit: bool = False  # sell whatever is held at fill time


class _Run:
    """Runtime bundle for one sleeve."""

    def __init__(self, spec: StrategySpec, strategy: Strategy, sleeve: Sleeve) -> None:
        self.sid = spec.id
        self.spec = spec
        self.strategy = strategy
        self.sleeve = sleeve
        self.symbols: list[str] = list(strategy.symbols)
        self.pending: dict[str, _Order] = {}
        self.fills: list[Fill] = []
        self.dirty = True
        # filled by _prepare_sleeve
        self.prepared: dict[str, pd.DataFrame] = {}
        self.arrays: dict[str, dict[str, np.ndarray]] = {}
        self.tf_index: pd.DatetimeIndex = pd.DatetimeIndex([], tz="UTC")
        self.tf_times: list[pd.Timestamp] = []
        self.tf_close: dict[str, list[float]] = {}
        self.eval_k: np.ndarray = np.zeros(0, dtype=np.int64)
        self.max_fee = 0.0


def _to_utc(t: Any) -> pd.Timestamp | None:
    if t is None:
        return None
    ts = pd.Timestamp(t)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _clean_base(df: pd.DataFrame, end: pd.Timestamp | None) -> pd.DataFrame:
    df = df[[c for c in OHLCV_COLUMNS if c in df.columns]].copy()
    if "volume" not in df.columns:
        df["volume"] = 0.0
    idx = pd.DatetimeIndex(df.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    df.index = idx
    df.index.name = "time"
    if not df.index.is_monotonic_increasing:
        df = df.sort_index()
    if df.index.has_duplicates:
        df = df[~df.index.duplicated(keep="last")]
    df = df.dropna(subset=["open", "close"])
    df = df.astype(float)
    hi = np.fmax(df["high"].to_numpy(), np.maximum(df["open"].to_numpy(), df["close"].to_numpy()))
    lo = np.fmin(df["low"].to_numpy(), np.minimum(df["open"].to_numpy(), df["close"].to_numpy()))
    df["high"], df["low"] = hi, lo
    if end is not None:
        df = df[df.index < end]
    return df


def _prepare_sleeve(run: _Run, base: dict[str, pd.DataFrame], base_index: pd.DatetimeIndex) -> None:
    strat = run.strategy
    tf = strat.timeframe
    secs = tf_seconds(tf)
    if secs < 3600 or secs % 3600:
        raise ValueError(f"sleeve {run.sid}: timeframe {tf!r} cannot be built from 1h base bars")
    td = tf_delta(tf)
    last_close = base_index[-1] + HOUR
    frames: dict[str, pd.DataFrame] = {}
    for s in run.symbols:
        df = base[s]
        if tf != BASE_TF:
            df = resample_ohlcv(df, tf)
            df = df[df.index + td <= last_close]  # drop the incomplete trailing bar
        frames[s] = df
    frames = align_frames(frames)
    prepared = strat.prepare({s: df.copy() for s, df in frames.items()})
    run.prepared = prepared
    run.arrays = frames_to_arrays(prepared)
    idx = pd.DatetimeIndex(next(iter(prepared.values())).index)
    run.tf_index = idx
    run.tf_times = list(idx)
    run.tf_close = {s: run.arrays[s]["close"].tolist() for s in run.symbols}
    if len(idx):
        run.eval_k = base_index.searchsorted(idx + td, side="left").astype(np.int64) - 1
    else:
        run.eval_k = np.zeros(0, dtype=np.int64)


# ----------------------------------------------------------------------------- engine
def run_portfolio(
    config: BotConfig,
    base_frames: dict[str, pd.DataFrame],
    start: Any = None,
    end: Any = None,
    strategies: dict[str, Strategy] | None = None,
    min_amounts: dict[str, float] | None = None,
    min_order_jpy: dict[str, float] | None = None,
) -> PortfolioResult:
    """Backtest every enabled strategy of ``config`` jointly on 1h ``base_frames``.

    ``strategies`` (keyed by spec id) overrides construction from the registry.
    ``min_amounts`` (symbol -> min order size in base units) drops smaller orders.
    ``min_order_jpy`` (symbol -> min order value in JPY) also drops orders worth less than
    this at the time of the order. Use it to replay history with *today's* minimum order
    size relative to capital (0.001 BTC was ~¥2,000 in 2020 but ~¥10,000 now).
    """
    specs = config.enabled_strategies()
    if not specs:
        raise ValueError("config has no enabled strategies")
    capitals = config.sleeve_capitals()
    given = dict(strategies or {})
    start_ts, end_ts = _to_utc(start), _to_utc(end)
    min_amounts = dict(min_amounts or {})
    min_jpy = dict(min_order_jpy or {})

    def min_qty(s: str, px: float) -> float:
        m = min_amounts.get(s, 0.0)
        j = min_jpy.get(s, 0.0)
        if j > 0 and px == px and px > 0:
            m = max(m, j / px)
        return m

    def mins_at(prices: dict[str, float]) -> dict[str, float]:
        return {s: min_qty(s, p) for s, p in prices.items()}

    costs = config.costs
    slip = float(costs.slippage_bps) / 1e4
    min_reb = float(config.execution.min_rebalance_weight)

    runs: list[_Run] = []
    for spec in specs:
        strat = given.get(spec.id)
        if strat is None:
            strat = create_strategy(spec.name, spec.symbols, spec.timeframe, spec.params)
        sleeve = Sleeve(spec.id, spec.style, float(capitals.get(spec.id, 0.0)), list(strat.symbols))
        runs.append(_Run(spec, strat, sleeve))

    all_syms: list[str] = []
    for r in runs:
        for s in r.symbols:
            if s not in all_syms:
                all_syms.append(s)
    missing = [s for s in all_syms if s not in base_frames]
    if missing:
        raise KeyError(f"base_frames missing symbols {missing}")

    base = {s: _clean_base(base_frames[s], end_ts) for s in all_syms}
    base_index: pd.DatetimeIndex | None = None
    for df in base.values():
        base_index = df.index if base_index is None else base_index.union(df.index)
    if base_index is None or len(base_index) == 0:
        raise ValueError("no base data in the requested window")
    base_index = pd.DatetimeIndex(base_index)
    n = len(base_index)
    k_start = 0 if start_ts is None else int(base_index.searchsorted(start_ts, side="left"))
    if k_start >= n:
        raise ValueError(f"start {start_ts} is after the last base bar {base_index[-1]}")

    # base arrays (python lists are faster than numpy scalars in the hot loop)
    O: dict[str, list[float]] = {}
    L: dict[str, list[float]] = {}
    CFF: dict[str, list[float]] = {}
    for s in all_syms:
        rdf = base[s].reindex(base_index)
        O[s] = rdf["open"].to_numpy(dtype=float).tolist()
        L[s] = rdf["low"].to_numpy(dtype=float).tolist()
        CFF[s] = rdf["close"].ffill().to_numpy(dtype=float).tolist()
    fee_rate = {s: float(costs.fee_for(s)) for s in all_syms}

    for r in runs:
        _prepare_sleeve(r, base, base_index)
        r.max_fee = max((fee_rate[s] for s in r.symbols), default=0.0)

    # evaluation schedule: base bar k -> [(run_idx, tf_bar_idx)]
    eval_map: dict[int, list[tuple[int, int]]] = {}
    for ri, r in enumerate(runs):
        warm = max(0, int(r.strategy.warmup_bars))
        for j, k in enumerate(r.eval_k.tolist()):
            if k < k_start - 1 or j + 1 < warm:
                continue
            eval_map.setdefault(k, []).append((ri, j))

    risk = RiskManager(config.risk)
    sleeves = {r.sid: r.sleeve for r in runs}
    run_by_id = {r.sid: r for r in runs}
    open_times: list[pd.Timestamp] = list(base_index)
    n_marks = n - k_start + 1
    mark_index = pd.DatetimeIndex([base_index[k_start]]).append(base_index[k_start:] + HOUR)
    mark_index.name = "time"
    eq_rec = np.zeros((len(runs), n_marks))
    qty_rec = [np.full((n_marks, len(r.symbols)), np.nan) for r in runs]
    events: list[str] = []
    actions_log: list[RiskAction] = []
    exposure_on = risk.exposure_check_enabled

    def record_fill(r: _Run, t: pd.Timestamp, sym: str, side: Side, q: float, px: float, fee: float, reason: str, note: str) -> None:
        r.sleeve.apply_fill(sym, side, q, px, fee)
        r.fills.append(NotedFill(t, r.sid, sym, side, q, px, fee, reason, note))
        r.dirty = True

    def queue_exit(r: _Run, note: str) -> None:
        r.pending = {
            s: _Order(-pos.qty, "risk", note, full_exit=True)
            for s, pos in r.sleeve.positions.items()
            if pos.is_open
        }

    def execute_pending(r: _Run, k: int, t: pd.Timestamp) -> None:
        sl = r.sleeve
        items = sorted(r.pending.items(), key=lambda kv: 0 if (kv[1].full_exit or kv[1].delta < 0) else 1)
        done = []
        for s, od in items:
            o = O[s][k]
            if o != o:  # no bar for this symbol yet -> keep the order queued
                continue
            done.append(s)
            if od.full_exit or od.delta < 0:
                q = sl.qty(s) if od.full_exit else min(-od.delta, sl.qty(s))
                if q <= EPS:
                    continue
                px = o * (1.0 - slip)
                record_fill(r, t, s, Side.SELL, q, px, fee_rate[s] * q * px, od.reason, od.note)
            else:
                if not risk.is_buy_allowed(sl, t):
                    continue
                f = fee_rate[s]
                px = o * (1.0 + slip)
                q = min(od.delta, sl.cash / (px * (1.0 + f)) * (1.0 - 1e-12))
                if q <= EPS or q + EPS < min_qty(s, px):
                    continue
                record_fill(r, t, s, Side.BUY, q, px, f * q * px, od.reason, od.note)
        for s in done:
            del r.pending[s]

    def check_stops(r: _Run, k: int, t: pd.Timestamp) -> None:
        sl = r.sleeve
        for s, stop in list(sl.stops.items()):
            o, lo = O[s][k], L[s][k]
            if o != o or lo != lo:
                continue
            px = sl.stop_fill_price(s, o, lo)
            if px is None:
                continue
            q = sl.qty(s)
            fpx = px * (1.0 - slip)
            note = f"stop {stop:.10g}" + (" (gap)" if px == o else "")
            record_fill(r, t, s, Side.SELL, q, fpx, fee_rate[s] * q * fpx, "stop", note)
            sl.stopped_since_last_bar.add(s)
            sl.stats.stops_hit += 1
            r.pending.pop(s, None)

    def pending_buys_except(r_skip: _Run) -> dict[str, float]:
        out: dict[str, float] = {}
        for r in runs:
            if r is r_skip:
                continue
            for s, od in r.pending.items():
                if not od.full_exit and od.delta > 0:
                    out[s] = out.get(s, 0.0) + od.delta
        return out

    def evaluate(r: _Run, j: int, now: pd.Timestamp, base_prices: dict[str, float]) -> None:
        sl = r.sleeve
        prices: dict[str, float] = {}
        for s in r.symbols:
            p = r.tf_close[s][j]
            if p != p:
                p = base_prices.get(s, math.nan)
            prices[s] = p
        sl.on_bar_closed(r.tf_times[j])
        ctx = BarContext(
            i=j,
            index=r.tf_index,
            frames=r.prepared,
            arrays=r.arrays,
            weights=sl.weights(prices),
            entry_price=sl.entry_prices(),
            bars_held=sl.bars_held(),
            stopped=sl.stopped_since_last_bar,
            state=sl.state,
        )
        sig = r.strategy.on_bar(ctx)
        if not isinstance(sig, Signal):
            raise TypeError(f"{r.sid}: on_bar must return Signal, got {type(sig).__name__}")
        sl.stopped_since_last_bar = set()
        mins = mins_at(prices)
        deltas = sl.target_deltas(sig.weights, prices, r.max_fee, min_reb, mins)
        if deltas:
            if exposure_on:
                deltas = risk.filter_deltas(
                    sl, deltas, now, prices=base_prices, sleeves=sleeves, pending_buys=pending_buys_except(r)
                )
                deltas = {s: d for s, d in deltas.items() if abs(d) + EPS >= mins.get(s, 0.0)}
            else:
                deltas = risk.filter_deltas(sl, deltas, now)
        if sig.weights is None:
            pending = r.pending  # "hold": no new trades, but queued (unfilled) orders stay
        else:
            # new targets were computed from current holdings -> they replace queued signal
            # orders; queued risk exits always win
            pending = {s: od for s, od in r.pending.items() if od.reason == "risk"}
            for s, d in deltas.items():
                if s not in pending:
                    pending[s] = _Order(d, "signal", sig.note)
            r.pending = pending
        stops: dict[str, float] = {}
        for s, v in (sig.stops or {}).items():
            if s not in sl.positions or v is None or not (v > 0):
                continue
            q = sl.qty(s)
            od = pending.get(s)
            if od is not None:
                q = 0.0 if od.full_exit else q + od.delta
            if q > EPS:
                stops[s] = float(v)
        sl.stops = stops

    def close_step(k: int, now: pd.Timestamp, m: int) -> None:
        prices = {s: CFF[s][k] for s in all_syms} if k >= 0 else {s: math.nan for s in all_syms}
        actions = risk.on_mark(sleeves, prices, now)
        eqs = risk.last_equity
        for ri, r in enumerate(runs):
            eq_rec[ri, m] = eqs[r.sid]
            if r.dirty:
                pos = r.sleeve.positions
                qty_rec[ri][m] = [pos[s].qty for s in r.symbols]
                r.dirty = False
        for a in actions:
            actions_log.append(a)
            events.append(str(a))
            if a.type == RiskActionType.PAUSE_SLEEVE and a.sleeve_id in run_by_id:
                queue_exit(run_by_id[a.sleeve_id], "sleeve drawdown pause")
            elif a.type == RiskActionType.KILL_SWITCH:
                for r in runs:
                    queue_exit(r, "kill switch")
        for ri, j in eval_map.get(k, ()):
            evaluate(runs[ri], j, now, prices)

    # ---- simulation
    close_step(k_start - 1, base_index[k_start], 0)
    for k in range(k_start, n):
        t_open = open_times[k]
        for r in runs:
            if r.pending:
                execute_pending(r, k, t_open)
        for r in runs:
            if r.sleeve.stops:
                check_stops(r, k, t_open)
        close_step(k, t_open + HOUR, k - k_start + 1)

    # ---- results
    sleeve_results: dict[str, SleeveResult] = {}
    price_mat = {s: np.asarray([CFF[s][k_start - 1] if k_start > 0 else math.nan] + CFF[s][k_start:], dtype=float) for s in all_syms}
    for ri, r in enumerate(runs):
        eq = pd.Series(eq_rec[ri], index=mark_index, name=r.sid)
        q = pd.DataFrame(qty_rec[ri], index=mark_index, columns=r.symbols).ffill().fillna(0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            w = pd.DataFrame(
                {s: np.nan_to_num(q[s].to_numpy() * price_mat[s]) / eq.to_numpy() for s in r.symbols},
                index=mark_index,
            )
        w = w.replace([np.inf, -np.inf], 0.0).fillna(0.0)
        sleeve_results[r.sid] = SleeveResult(
            sleeve_id=r.sid,
            strategy_name=r.strategy.name or r.spec.name,
            style=r.spec.style,
            timeframe=r.strategy.timeframe,
            symbols=list(r.symbols),
            equity=eq,
            fills=r.fills,
            weights=w,
            metrics=compute_metrics(eq, r.fills),
            sleeve=r.sleeve,
            capital=r.sleeve.initial_capital,
            params=dict(r.strategy.params),
        )

    total = pd.Series(eq_rec.sum(axis=0), index=mark_index, name="total")
    equity_by_style: dict[str, pd.Series] = {}
    style_metrics: dict[str, dict[str, float]] = {}
    for style in Style:
        members = [sr for sr in sleeve_results.values() if sr.style == style]
        if not members:
            continue
        se = sum((sr.equity for sr in members[1:]), members[0].equity.copy()).rename(style.value)
        equity_by_style[style.value] = se
        style_metrics[style.value] = compute_metrics(se, [f for sr in members for f in sr.fills])
    all_fills = [f for sr in sleeve_results.values() for f in sr.fills]

    init_total = float(total.iloc[0])
    benchmarks: dict[str, pd.Series] = {}
    benchmark_metrics: dict[str, dict[str, float]] = {}
    for s in all_syms:
        opens = np.asarray(O[s][k_start:], dtype=float)
        valid = np.nonzero(~np.isnan(opens))[0]
        vals = np.full(n_marks, init_total)
        listed_frac = 0.0
        if len(valid):
            k0 = int(valid[0])
            ref = opens[k0]
            closes = np.asarray(CFF[s][k_start:], dtype=float)
            vals[1 + k0 :] = init_total * closes[k0:] / ref
            listed_frac = (n_marks - 1 - k0) / max(1, n_marks - 1)
        b = pd.Series(vals, index=mark_index, name=f"bh_{s}")
        benchmarks[s] = b
        benchmark_metrics[s] = compute_metrics(b, exposure=listed_frac)

    return PortfolioResult(
        equity=total,
        equity_by_style=equity_by_style,
        sleeves=sleeve_results,
        metrics=compute_metrics(total, all_fills),
        benchmarks=benchmarks,
        events=events,
        style_metrics=style_metrics,
        benchmark_metrics=benchmark_metrics,
        risk_actions=actions_log,
        risk_state=risk.to_dict(),
        capital=init_total,
        start=mark_index[0],
        end=mark_index[-1],
    )


def run_single(
    strategy: Strategy,
    base_frames: dict[str, pd.DataFrame],
    capital: float = 1_000_000.0,
    costs: CostConfig | None = None,
    start: Any = None,
    end: Any = None,
    risk: RiskConfig | None = None,
    *,
    execution: ExecutionConfig | None = None,
    min_amounts: dict[str, float] | None = None,
    min_order_jpy: dict[str, float] | None = None,
    sleeve_id: str | None = None,
) -> PortfolioResult:
    """Backtest one strategy in a single sleeve holding all ``capital``.

    ``risk=None`` disables every risk rule (pure strategy research); pass a RiskConfig to
    apply circuit breakers. ``costs`` defaults to ``CostConfig()``.
    """
    sid = sleeve_id or strategy.name or "sleeve"
    spec = StrategySpec(
        id=sid,
        name=strategy.name,
        style=strategy.style,
        symbols=list(strategy.symbols),
        timeframe=strategy.timeframe,
        params=dict(strategy.params),
    )
    cfg = BotConfig(
        capital_jpy=float(capital),
        style_allocation={strategy.style.value: 1.0},
        risk=risk if risk is not None else no_limits_config(),
        execution=execution or ExecutionConfig(),
        costs=costs or CostConfig(),
        strategies=[spec],
    )
    return run_portfolio(
        cfg, base_frames, start=start, end=end, strategies={sid: strategy},
        min_amounts=min_amounts, min_order_jpy=min_order_jpy,
    )
