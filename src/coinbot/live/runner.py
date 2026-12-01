"""Live / paper trading loop.

One ``step()`` (every ``poll_seconds``):

1. Fetch tickers for every traded symbol.
2. Stops: any sleeve holding a symbol whose bid is at/below its active stop gets a full
   exit queued (reason "stop") and the strategy is told via ``ctx.stopped`` next bar.
3. Risk: mark every sleeve, let the RiskManager decide pauses / kill switch / daily limit.
4. Bars: once per closed 1h bar (plus a settle delay), refresh candles, and for every
   sleeve whose strategy-timeframe bar just closed, run ``on_bar`` exactly like the
   backtester does and replace that sleeve's pending orders with the new deltas.
5. Risk-filter pending orders (buys blocked for paused/halted sleeves, daily limit).
6. Net + execute pending orders (``NettingExecutor``); unfilled parts stay pending.
7. Journal fills/events/equity, persist state atomically, reconcile with the exchange.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from coinbot.config import BotConfig
from coinbot.core.timeframes import drop_unclosed, resample_ohlcv, tf_delta
from coinbot.core.types import Fill, Style
from coinbot.exchange.base import Exchange, ExchangeError
from coinbot.live.execution import NettingExecutor, PendingOrder
from coinbot.live.notify import Notifier
from coinbot.live.state import StateStore
from coinbot.portfolio.sleeve import Position, Sleeve
from coinbot.risk.manager import RiskAction, RiskActionType, RiskManager
from coinbot.strategies.base import BarContext, Strategy, align_frames, create_strategy, frames_to_arrays

log = logging.getLogger("coinbot.runner")

STATE_VERSION = 1


def utcnow() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


@dataclass
class SleeveRuntime:
    sleeve: Sleeve
    strategy: Strategy


class Runner:
    def __init__(
        self,
        cfg: BotConfig,
        exchange: Exchange,
        feed: Any,  # coinbot.data.feed.LiveCandleFeed (refresh(pair, now) -> 1h DataFrame)
        store: StateStore,
        notifier: Notifier | None = None,
        settle_seconds: float = 20.0,
    ) -> None:
        self.cfg = cfg
        self.ex = exchange
        self.feed = feed
        self.store = store
        self.notify = notifier or Notifier(None)
        self.settle = pd.Timedelta(seconds=settle_seconds)
        self.risk = RiskManager(cfg.risk)
        self.executor = NettingExecutor(exchange, cfg.execution, cfg.risk)
        self.rt: dict[str, SleeveRuntime] = {}
        self.pending: list[PendingOrder] = []
        self.last_base_bar: pd.Timestamp | None = None  # open time of last 1h bar processed
        self.last_equity_log: pd.Timestamp | None = None
        self.last_reconcile: pd.Timestamp | None = None
        self.base: dict[str, pd.DataFrame] = {}
        self.consecutive_errors = 0
        self._last_prices: dict[str, float] = {}
        # sleeve_id -> latest strategy decision (shown by `coinbot dashboard`)
        self.last_signals: dict[str, dict[str, Any]] = {}

    # ================================================================== setup
    @property
    def symbols(self) -> list[str]:
        out: list[str] = []
        for r in self.rt.values():
            for s in r.strategy.symbols:
                if s not in out:
                    out.append(s)
        return out

    def setup(self, fresh_ok: bool = True) -> None:
        specs = self.cfg.enabled_strategies()
        strategies = {s.id: create_strategy(s.name, s.symbols, s.timeframe, s.params) for s in specs}
        saved = self.store.load()
        if saved:
            if saved.get("version") != STATE_VERSION:
                raise RuntimeError(f"state version {saved.get('version')} != {STATE_VERSION}")
            sleeves = {d["sleeve_id"]: Sleeve.from_dict(d) for d in saved["sleeves"]}
            if set(sleeves) != set(strategies):
                raise RuntimeError(
                    "strategy ids in config differ from saved state "
                    f"(config={sorted(strategies)}, state={sorted(sleeves)}). Either restore the old "
                    "config, or close positions and start over with `coinbot reset-state`."
                )
            for sid, sl in sleeves.items():
                missing = set(strategies[sid].symbols) - set(sl.symbols)
                if missing:
                    raise RuntimeError(f"sleeve {sid}: symbols {missing} added since last run; reset state to change symbols")
            self.risk = RiskManager.from_dict(saved["risk"], self.cfg.risk) if saved.get("risk") else self.risk
            self.pending = [PendingOrder.from_dict(p) for p in saved.get("pending", [])]
            self.last_base_bar = pd.Timestamp(saved["last_base_bar"]) if saved.get("last_base_bar") else None
            self.last_signals = dict(saved.get("last_signals") or {})
            log.info("resumed state with %d sleeves, %d pending orders", len(sleeves), len(self.pending))
        else:
            if not fresh_ok:
                raise RuntimeError("no saved state")
            sleeves = self._fresh_sleeves(specs, strategies)
        self.rt = {sid: SleeveRuntime(sleeves[sid], strategies[sid]) for sid in strategies}
        self._check_capital_vs_minimums()

    def _fresh_sleeves(self, specs, strategies: dict[str, Strategy]) -> dict[str, Sleeve]:
        """New sleeves holding their share of ``capital_jpy`` and, in kind, of ``capital_assets``.

        A coin taken over in kind is booked at the current price (its cost basis for the
        sleeve's P&L), so every sleeve starts at exactly its share of total capital.
        """
        shares = self.cfg.sleeve_shares()
        pairs = self.cfg.asset_pairs()
        prices = {pair: self.ex.get_ticker(pair).last for pair in pairs.values()}
        total = self.cfg.start_value(prices)
        sleeves: dict[str, Sleeve] = {}
        for s in specs:
            syms = list(strategies[s.id].symbols)
            missing = [pair for pair in pairs.values() if pair not in syms]
            if missing:
                raise RuntimeError(
                    f"sleeve {s.id} does not trade {missing}, so it cannot take over capital_assets in kind. "
                    "Every enabled strategy must trade each coin in capital_assets (or sell it to JPY first)."
                )
            f = shares[s.id]
            sl = Sleeve(s.id, s.style, total * f, syms, cash=float(self.cfg.capital_jpy) * f)
            for a, pair in pairs.items():
                sl.positions[pair] = Position(qty=float(self.cfg.capital_assets[a]) * f, avg_price=prices[pair])
            sleeves[s.id] = sl
        held = {a: q for a, q in self.cfg.capital_assets.items() if q > 0}
        log.info(
            "fresh start: total ¥%.0f (cash ¥%.0f%s) -> %s", total, self.cfg.capital_jpy,
            f" + in kind {held}" if held else "", {k: round(total * v) for k, v in shares.items()},
        )
        return sleeves

    def warm_start(self, now: pd.Timestamp, days: int = 365) -> list[str]:
        """Replay the last ``days`` of history through every (fresh) sleeve's strategy with
        the backtester, adopt the resulting strategy state, and queue orders so the live
        sleeve holds what the backtest would hold right now.

        Without this, a freshly started bot sits flat until each strategy sees a brand-new
        entry signal (which can take weeks for trend strategies), and live results would
        diverge from the backtest. Only call it on a fresh start.
        """
        from coinbot.backtest.engine import run_single
        from coinbot.strategies.base import create_strategy

        notes: list[str] = []
        start = now - pd.Timedelta(days=days)
        tickers = {s: self.ex.get_ticker(s) for s in self.symbols}
        prices = {s: t.last for s, t in tickers.items()}
        for sid, r in self.rt.items():
            sl, st = r.sleeve, r.strategy
            frames = {s: self.feed.refresh(s, now) for s in st.symbols}
            if any(df is None or df.empty for df in frames.values()):
                notes.append(f"{sid}: no history, cold start")
                continue
            replay_st = create_strategy(st.name, list(st.symbols), st.timeframe, dict(st.params))
            res = run_single(
                replay_st, frames, capital=sl.initial_capital, costs=self.cfg.costs, start=start,
                execution=self.cfg.execution, sleeve_id=sid,
            )
            sim = res.sleeves[sid].sleeve
            w = sim.weights(prices)
            sl.state = sim.state
            sl.last_bar_time = sim.last_bar_time
            fee = max(self.ex.market_rules(s).taker_fee for s in st.symbols)
            mins = {s: self.ex.market_rules(s).min_amount for s in st.symbols}
            deltas = sl.target_deltas(w, prices, fee, 0.0, mins)
            for s, d in deltas.items():
                self.pending.append(PendingOrder(sid, s, d, "signal"))
            sl.stops = {s: v for s, v in sim.stops.items() if deltas.get(s, 0) > 0 or sl.positions[s].is_open}
            held = {s: round(x, 2) for s, x in w.items() if x > 0}
            self.last_signals[sid] = {
                "bar": sim.last_bar_time.isoformat() if sim.last_bar_time is not None else None,
                "time": now.isoformat(),
                "weights": {s: round(float(x), 4) for s, x in w.items()},
                "stops": {s: float(v) for s, v in sl.stops.items()},
                "note": "warm start (replay of the last year)",
            }
            trades = ", ".join(f"{'buy' if d > 0 else 'sell'} {abs(d):.8g} {s}" for s, d in deltas.items())
            notes.append(f"{sid}: warm start -> target {held or 'flat'}" + (f" ({trades})" if trades else ""))
            log.info("%s warm start (replay %s -> %s): weights %s", sid, start.date(), now, held or "flat")
        return notes

    def _check_capital_vs_minimums(self) -> None:
        for sid, r in self.rt.items():
            for sym in r.strategy.symbols:
                try:
                    rules = self.ex.market_rules(sym)
                    px = self.ex.get_ticker(sym).last
                except ExchangeError as e:
                    log.warning("cannot check minimums for %s: %s", sym, e)
                    continue
                min_jpy = max(rules.min_amount * px, rules.min_notional_jpy)
                # rotation-style strategies hold only their top_k symbols at a time
                n_held = min(len(r.strategy.symbols), int(r.strategy.params.get("top_k") or len(r.strategy.symbols)))
                per_sym = r.sleeve.initial_capital / max(1, n_held)
                if per_sym < 3 * min_jpy:
                    log.warning(
                        "sleeve %s: ~¥%.0f per symbol for %s is < 3x the exchange minimum order (¥%.0f); "
                        "small rebalances will often be skipped. Consider more capital or fewer sleeves.",
                        sid, per_sym, sym, min_jpy,
                    )

    # ================================================================== loop
    def run_forever(self) -> None:
        self.notify.send(f"started in {self.cfg.mode} mode with {len(self.rt)} sleeves")
        while True:
            t0 = time.monotonic()
            try:
                self.step(utcnow())
                self.consecutive_errors = 0
            except KeyboardInterrupt:
                raise
            except Exception as e:  # noqa: BLE001 - keep the loop alive, but shout
                self.consecutive_errors += 1
                log.exception("step failed (%d in a row)", self.consecutive_errors)
                if self.consecutive_errors in (3, 20, 100):
                    self.notify.send(f"step failing repeatedly ({self.consecutive_errors}x): {e}")
            elapsed = time.monotonic() - t0
            backoff = min(300.0, self.cfg.poll_seconds * (2 ** min(self.consecutive_errors, 4)))
            time.sleep(max(1.0, (backoff if self.consecutive_errors else self.cfg.poll_seconds) - elapsed))

    def step(self, now: pd.Timestamp) -> None:
        tickers = {s: self.ex.get_ticker(s) for s in self.symbols}
        prices = {s: t.last for s, t in tickers.items()}
        self._last_prices = prices
        sleeves = {sid: r.sleeve for sid, r in self.rt.items()}
        events: list[tuple[str, str]] = []

        # 2) stops
        for sid, r in self.rt.items():
            sl = r.sleeve
            for sym, stop in list(sl.stops.items()):
                if sl.positions[sym].is_open and tickers[sym].bid <= stop:
                    self._replace_pending(sid, sym, -sl.qty(sym), "stop")
                    sl.stopped_since_last_bar.add(sym)
                    sl.stats.stops_hit += 1
                    del sl.stops[sym]
                    events.append(("stop", f"{sid} {sym} stop {stop:,.0f} hit (bid {tickers[sym].bid:,.0f})"))

        # 3) risk
        for action in self.risk.on_mark(sleeves, prices, now):
            events.append(self._apply_risk_action(action, prices))

        # 4) bars
        newest_closed = (now - pd.Timedelta(hours=1) - self.settle).floor("1h")
        if self.last_base_bar is None or newest_closed > self.last_base_bar:
            self._on_new_base_bar(now, prices, events)
            self.last_base_bar = newest_closed

        # 5) risk filter
        self.pending = self._risk_filter(self.pending, now)

        # 6) execute
        fills: list[Fill] = []
        if self.pending:
            rep = self.executor.execute(self.pending, sleeves, now.to_pydatetime())
            fills, self.pending = rep.fills, rep.remaining
            for n in rep.notes:
                events.append(("execution", n))

        # 7) journal + persist
        self.store.append_fills(fills)
        for f in fills:
            self.notify.send(
                f"{f.sleeve}: {f.side.value.upper()} {f.amount:.8g} {f.symbol} @ ¥{f.price:,.0f} ({f.reason})"
            )
        for kind, msg in events:
            if msg:
                self.store.append_event(now.to_pydatetime(), kind, msg)
                if kind in ("risk", "stop", "kill", "reconcile"):
                    self.notify.send(msg)
        eq = {sid: s.equity(prices) for sid, s in sleeves.items()}
        if self.last_equity_log is None or now - self.last_equity_log >= pd.Timedelta(minutes=5) or fills:
            self.store.append_equity(now.to_pydatetime(), sum(eq.values()), eq)
            self.last_equity_log = now
        self.save()
        if self.last_reconcile is None or now - self.last_reconcile >= pd.Timedelta(minutes=30):
            self.reconcile(now)
            self.last_reconcile = now

    # ================================================================== bars & strategies
    def _on_new_base_bar(self, now: pd.Timestamp, prices: dict[str, float], events: list) -> None:
        for sym in self.symbols:
            try:
                self.base[sym] = self.feed.refresh(sym, now)
            except Exception as e:  # noqa: BLE001
                log.warning("candle refresh failed for %s: %s", sym, e)
                if sym not in self.base:
                    raise
        for sid, r in self.rt.items():
            sl, st = r.sleeve, r.strategy
            frames = {}
            for sym in st.symbols:
                df = self.base.get(sym)
                if df is None or df.empty:
                    frames = {}
                    break
                tf_df = drop_unclosed(resample_ohlcv(df, st.timeframe), st.timeframe, now)
                keep = max(3 * st.warmup_bars, 500)
                frames[sym] = tf_df.iloc[-keep:]
            if not frames:
                log.warning("%s: no candle data yet", sid)
                continue
            frames = align_frames(frames)
            last_bar = max(df.index[-1] for df in frames.values())
            if sl.last_bar_time is not None and last_bar <= sl.last_bar_time:
                continue  # this sleeve's timeframe bar has not closed yet
            if sl.last_bar_time is not None and last_bar - sl.last_bar_time > tf_delta(st.timeframe):
                missed = int((last_bar - sl.last_bar_time) / tf_delta(st.timeframe)) - 1
                events.append(("warning", f"{sid}: skipped {missed} bar(s) while offline"))
            prepared = st.prepare({s: df.copy() for s, df in frames.items()})
            index = next(iter(prepared.values())).index
            arrays = frames_to_arrays(prepared)
            i = len(index) - 1
            if i + 1 < st.warmup_bars:
                # same rule as the backtester: no decisions until warm-up history exists
                log.warning("%s: only %d bars, strategy needs %d warm-up bars; skipping", sid, i + 1, st.warmup_bars)
                continue
            sl.on_bar_closed(last_bar)
            # size with live prices (fall back to the bar close)
            px = {s: prices.get(s) or float(arrays[s]["close"][i]) for s in st.symbols}
            ctx = BarContext(
                i=i,
                index=index,
                frames=prepared,
                arrays=arrays,
                weights=sl.weights(px),
                entry_price=sl.entry_prices(),
                bars_held=sl.bars_held(),
                stopped=sl.stopped_since_last_bar,
                state=sl.state,
            )
            sig = st.on_bar(ctx)
            sl.stopped_since_last_bar = set()
            self.last_signals[sid] = {
                "bar": last_bar.isoformat(),
                "time": now.isoformat(),
                "weights": None if sig.weights is None else {
                    s: (None if w is None else round(float(w), 4)) for s, w in sig.weights.items()
                },
                "stops": {s: float(v) for s, v in (sig.stops or {}).items() if v is not None},
                "note": sig.note or "",
            }
            fee = max(self.ex.market_rules(s).taker_fee for s in st.symbols)
            mins = {s: self.ex.market_rules(s).min_amount for s in st.symbols}
            deltas = sl.target_deltas(sig.weights, px, fee, self.cfg.execution.min_rebalance_weight, mins)
            # stops apply to what the sleeve holds (or is about to hold)
            sl.stops = {
                s: float(v) for s, v in sig.stops.items() if sl.positions[s].is_open or deltas.get(s, 0) > 0
            }
            if sig.weights is not None:
                # a new signal supersedes this sleeve's unfilled signal orders (not stop/risk exits)
                self.pending = [p for p in self.pending if not (p.sleeve_id == sid and p.reason == "signal")]
                for s, d in deltas.items():
                    self.pending.append(PendingOrder(sid, s, d, "signal"))
            log.info(
                "%s bar %s -> weights=%s stops=%s note=%s deltas=%s",
                sid, last_bar, sig.weights, {k: round(v) for k, v in sl.stops.items()}, sig.note,
                {k: round(v, 8) for k, v in deltas.items()},
            )

    # ================================================================== risk glue
    def _apply_risk_action(self, action: RiskAction, prices: dict[str, float]) -> tuple[str, str]:
        if action.type in (RiskActionType.PAUSE_SLEEVE, RiskActionType.KILL_SWITCH):
            targets = [action.sleeve_id] if action.sleeve_id else list(self.rt)
            for t in targets:
                sl = self.rt[t].sleeve
                for sym in sl.symbols:
                    if sl.positions[sym].is_open:
                        self._replace_pending(t, sym, -sl.qty(sym), "risk")
                # drop queued buys of the flattened sleeve(s)
                self.pending = [p for p in self.pending if not (p.sleeve_id == t and p.qty > 0)]
            return ("kill" if action.type == RiskActionType.KILL_SWITCH else "risk"), action.message
        return "risk", action.message

    def _risk_filter(self, pending: list[PendingOrder], now: pd.Timestamp) -> list[PendingOrder]:
        """Drop/shrink buys the risk manager does not allow right now (sells always pass)."""
        sleeves = {sid: r.sleeve for sid, r in self.rt.items()}
        prices = {s: self._last_prices.get(s, math.nan) for s in self.symbols}
        out: list[PendingOrder] = []
        queued_buys: dict[str, float] = {}
        for p in pending:
            if p.qty < 0:
                out.append(p)
                continue
            allowed = self.risk.filter_deltas(
                self.rt[p.sleeve_id].sleeve, {p.symbol: p.qty}, now,
                prices=prices, sleeves=sleeves, pending_buys=queued_buys,
            )
            q = allowed.get(p.symbol, 0.0)
            if q > 0:
                out.append(PendingOrder(p.sleeve_id, p.symbol, q, p.reason, p.created))
                queued_buys[p.symbol] = queued_buys.get(p.symbol, 0.0) + q
        return out

    def _replace_pending(self, sid: str, sym: str, qty: float, reason: str) -> None:
        self.pending = [p for p in self.pending if not (p.sleeve_id == sid and p.symbol == sym)]
        if abs(qty) > 0:
            self.pending.append(PendingOrder(sid, sym, qty, reason))

    # ================================================================== persistence & checks
    def snapshot(self) -> dict[str, Any]:
        return {
            "version": STATE_VERSION,
            "mode": self.cfg.mode,
            "saved_at": utcnow().isoformat(),
            "sleeves": [r.sleeve.to_dict() for r in self.rt.values()],
            "pending": [p.to_dict() for p in self.pending],
            "risk": self.risk.to_dict(),
            "last_base_bar": self.last_base_bar.isoformat() if self.last_base_bar is not None else None,
            "last_signals": self.last_signals,
            "exchange": self.ex.to_dict() if hasattr(self.ex, "to_dict") else None,
        }

    def save(self) -> None:
        self.store.save(self.snapshot())

    def reconcile(self, now: pd.Timestamp) -> list[str]:
        """Compare what the sleeves think they own with the real account balances."""
        try:
            bal = self.ex.get_balances()
        except ExchangeError as e:
            log.warning("reconcile: balance fetch failed: %s", e)
            return []
        need: dict[str, float] = {"jpy": 0.0}
        for r in self.rt.values():
            need["jpy"] += max(0.0, r.sleeve.cash)
            for sym, pos in r.sleeve.positions.items():
                base = sym.split("_")[0]
                need[base] = need.get(base, 0.0) + pos.qty
        problems = []
        for ccy, q in need.items():
            have = bal.get(ccy, 0.0)
            tol = 1.0 if ccy == "jpy" else 1e-8
            if have + tol < q * (1 - 1e-6):
                problems.append(f"{ccy}: sleeves hold {q:.8g} but the account has only {have:.8g}")
        for msg in problems:
            log.error("RECONCILE %s", msg)
            self.store.append_event(now.to_pydatetime(), "reconcile", msg)
            self.notify.send(f"RECONCILE mismatch: {msg}")
        return problems

    # ================================================================== reporting
    def status(self, prices: dict[str, float] | None = None) -> dict[str, Any]:
        if prices is None:
            prices = {s: self.ex.get_ticker(s).last for s in self.symbols}
        rows = []
        for sid, r in self.rt.items():
            sl = r.sleeve
            eq = sl.equity(prices)
            rows.append(
                {
                    "sleeve": sid,
                    "strategy": r.strategy.name,
                    "style": sl.style.value,
                    "tf": r.strategy.timeframe,
                    "capital": sl.initial_capital,
                    "equity": eq,
                    "pnl_pct": eq / sl.initial_capital - 1.0,
                    "drawdown": sl.drawdown(prices),
                    "positions": {s: round(p.qty, 8) for s, p in sl.positions.items() if p.is_open},
                    "stops": {s: round(v) for s, v in sl.stops.items()},
                    "trades": sl.stats.trades,
                    "fees": sl.stats.fees_paid,
                    "paused_until": sl.paused_until.isoformat() if sl.paused_until is not None else None,
                    "halted": sl.halted,
                }
            )
        total = sum(r["equity"] for r in rows)
        cap = sum(r["capital"] for r in rows)
        by_style = {}
        for st in Style:
            e = sum(r["equity"] for r in rows if r["style"] == st.value)
            c = sum(r["capital"] for r in rows if r["style"] == st.value)
            by_style[st.value] = {"equity": e, "pnl_pct": (e / c - 1.0) if c else math.nan}
        return {
            "time": utcnow().isoformat(),
            "mode": self.cfg.mode,
            "total_equity": total,
            "total_pnl_pct": total / cap - 1.0 if cap else math.nan,
            "by_style": by_style,
            "sleeves": rows,
            "pending": [p.to_dict() for p in self.pending],
            "prices": prices,
        }
