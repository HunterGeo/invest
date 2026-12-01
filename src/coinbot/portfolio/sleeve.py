"""Sleeve = one strategy's virtual sub-account (its own JPY cash + coin holdings).

All strategies share ONE real Coincheck spot account. Each sleeve gets a slice of the
bot's capital and is accounted for separately, exactly as if it were its own account.
The live engine nets the sleeves' trades into the minimum set of real orders and
attributes each real fill back to the sleeves; the backtester simply runs every sleeve
on its own. Because both use this class, backtest and live P&L are computed the same way.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import pandas as pd

from coinbot.core.types import Side, Style

EPS = 1e-12


@dataclass
class Position:
    qty: float = 0.0
    avg_price: float = 0.0
    bars_held: int = 0

    @property
    def is_open(self) -> bool:
        return self.qty > EPS


@dataclass
class SleeveStats:
    realized_pnl: float = 0.0
    fees_paid: float = 0.0
    trades: int = 0
    stops_hit: int = 0


@dataclass
class Sleeve:
    sleeve_id: str
    style: Style
    initial_capital: float
    symbols: list[str]
    cash: float = math.nan
    positions: dict[str, Position] = field(default_factory=dict)
    stops: dict[str, float] = field(default_factory=dict)
    state: dict[str, Any] = field(default_factory=dict)  # strategy's persistent state
    stopped_since_last_bar: set[str] = field(default_factory=set)
    peak_equity: float = math.nan
    paused_until: pd.Timestamp | None = None  # set by risk manager
    halted: bool = False  # set by risk manager; needs manual reset
    stats: SleeveStats = field(default_factory=SleeveStats)
    last_bar_time: pd.Timestamp | None = None  # open time of last bar processed

    def __post_init__(self) -> None:
        if math.isnan(self.cash):
            self.cash = float(self.initial_capital)
        if math.isnan(self.peak_equity):
            self.peak_equity = float(self.initial_capital)
        for s in self.symbols:
            self.positions.setdefault(s, Position())

    # ------------------------------------------------------------------ valuation
    def qty(self, symbol: str) -> float:
        return self.positions.get(symbol, Position()).qty

    def equity(self, prices: dict[str, float]) -> float:
        eq = self.cash
        for sym, pos in self.positions.items():
            if pos.is_open:
                p = prices.get(sym, math.nan)
                if p is None or math.isnan(p):
                    p = pos.avg_price  # no quote -> carry at cost (rare; logged by callers)
                eq += pos.qty * p
        return eq

    def weights(self, prices: dict[str, float]) -> dict[str, float]:
        eq = self.equity(prices)
        if eq <= EPS:
            return {s: 0.0 for s in self.positions}
        out = {}
        for sym, pos in self.positions.items():
            p = prices.get(sym, math.nan)
            if p is None or math.isnan(p):
                p = pos.avg_price
            out[sym] = pos.qty * p / eq if pos.is_open else 0.0
        return out

    def drawdown(self, prices: dict[str, float]) -> float:
        """Current drawdown from peak equity as a positive fraction."""
        eq = self.equity(prices)
        return 0.0 if self.peak_equity <= EPS else max(0.0, 1.0 - eq / self.peak_equity)

    def mark(self, prices: dict[str, float]) -> float:
        """Update peak equity with current prices; returns equity."""
        eq = self.equity(prices)
        if eq > self.peak_equity:
            self.peak_equity = eq
        return eq

    # ------------------------------------------------------------------ context for strategies
    def entry_prices(self) -> dict[str, float]:
        return {s: p.avg_price for s, p in self.positions.items() if p.is_open}

    def bars_held(self) -> dict[str, int]:
        return {s: p.bars_held for s, p in self.positions.items() if p.is_open}

    def on_bar_closed(self, bar_time: pd.Timestamp) -> None:
        """Advance per-position bar counters once per strategy bar."""
        for pos in self.positions.values():
            if pos.is_open:
                pos.bars_held += 1
        self.last_bar_time = bar_time

    # ------------------------------------------------------------------ order sizing
    def target_deltas(
        self,
        target_weights: dict[str, float | None] | None,
        prices: dict[str, float],
        fee_rate: float,
        min_rebalance: float = 0.0,
        min_amounts: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """Signed base-asset quantities to trade (+buy / -sell) to reach the targets.

        - ``None`` targets -> no trades; a ``None`` weight for one symbol -> leave it.
        - Symbols missing from ``target_weights`` go to 0.
        - Weight changes smaller than ``min_rebalance`` are skipped unless the move is
          to/from flat (entries and full exits always go through).
        - Buys are scaled down so cash never goes negative after fees (sell proceeds
          from the same rebalance are counted as available).
        - Orders smaller than ``min_amounts[symbol]`` are dropped (exchange minimum).
        """
        if target_weights is None:
            return {}
        keep = {s for s, w in target_weights.items() if w is None}
        target_weights = {s: w for s, w in target_weights.items() if w is not None}
        for sym, w in target_weights.items():
            if sym not in self.positions:
                raise KeyError(f"sleeve {self.sleeve_id} does not trade {sym}")
            if w < -EPS or w > 1.0 + 1e-6 or math.isnan(w):
                raise ValueError(f"sleeve {self.sleeve_id}: invalid weight {sym}={w}")
        total_w = sum(max(0.0, w) for w in target_weights.values())
        if total_w > 1.0 + 1e-6:
            raise ValueError(f"sleeve {self.sleeve_id}: weights sum to {total_w:.4f} > 1")

        eq = self.equity(prices)
        cur_w = self.weights(prices)
        min_amounts = min_amounts or {}
        deltas: dict[str, float] = {}
        for sym, pos in self.positions.items():
            if sym in keep:
                continue
            p = prices.get(sym, math.nan)
            if p is None or math.isnan(p) or p <= 0:
                continue  # cannot trade without a price
            tw = max(0.0, float(target_weights.get(sym, 0.0)))
            cw = cur_w.get(sym, 0.0)
            if tw <= EPS:
                d = -pos.qty  # full exit
            else:
                if cw > EPS and abs(tw - cw) < min_rebalance:
                    continue
                d = tw * eq / p - pos.qty
                if d < 0:
                    d = max(d, -pos.qty)
            if abs(d) <= EPS:
                continue
            deltas[sym] = d

        # cash constraint on buys
        sell_proceeds = sum(-d * prices[s] * (1.0 - fee_rate) for s, d in deltas.items() if d < 0)
        buy_cost = sum(d * prices[s] * (1.0 + fee_rate) for s, d in deltas.items() if d > 0)
        avail = self.cash + sell_proceeds
        if buy_cost > avail + EPS and buy_cost > 0:
            scale = max(0.0, avail / buy_cost) * (1.0 - 1e-9)
            for s in list(deltas):
                if deltas[s] > 0:
                    deltas[s] *= scale

        # exchange minimums
        out = {}
        for s, d in deltas.items():
            m = min_amounts.get(s, 0.0)
            if d < 0:
                left = self.positions[s].qty + d
                if EPS < left < m - EPS:
                    # a trim that would leave an unsellable remainder (< exchange minimum)
                    # becomes a full exit instead
                    d = -self.positions[s].qty
            if abs(d) + EPS < m:
                continue
            out[s] = d
        return out

    # ------------------------------------------------------------------ fills
    def apply_fill(self, symbol: str, side: Side, amount: float, price: float, fee_jpy: float) -> float:
        """Book a fill. Returns realized P&L (JPY, after this fill's fee) for sells, else 0."""
        if amount <= 0:
            return 0.0
        pos = self.positions.setdefault(symbol, Position())
        realized = 0.0
        if side == Side.BUY:
            cost = amount * price + fee_jpy
            new_qty = pos.qty + amount
            # average price includes fees so realized P&L is net of round-trip costs
            pos.avg_price = ((pos.avg_price * pos.qty) + cost) / new_qty if new_qty > EPS else 0.0
            if not pos.is_open:
                pos.bars_held = 0
            pos.qty = new_qty
            self.cash -= cost
        else:
            amount = min(amount, pos.qty)
            proceeds = amount * price - fee_jpy
            realized = proceeds - amount * pos.avg_price
            pos.qty -= amount
            self.cash += proceeds
            if pos.qty <= 1e-10:
                pos.qty = 0.0
                pos.avg_price = 0.0
                pos.bars_held = 0
                self.stops.pop(symbol, None)
        self.stats.realized_pnl += realized
        self.stats.fees_paid += fee_jpy
        self.stats.trades += 1
        return realized

    # ------------------------------------------------------------------ stops
    def stop_fill_price(self, symbol: str, bar_open: float, bar_low: float) -> float | None:
        """If this bar's range hits the active stop for ``symbol`` (while long), return the
        price the stop would fill at (gap-through -> the open), else None."""
        stop = self.stops.get(symbol)
        if stop is None or not self.positions.get(symbol, Position()).is_open:
            return None
        if bar_open <= stop:
            return bar_open
        if bar_low <= stop:
            return stop
        return None

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict[str, Any]:
        return {
            "sleeve_id": self.sleeve_id,
            "style": self.style.value,
            "initial_capital": self.initial_capital,
            "symbols": self.symbols,
            "cash": self.cash,
            "positions": {s: asdict(p) for s, p in self.positions.items()},
            "stops": self.stops,
            "state": self.state,
            "stopped_since_last_bar": sorted(self.stopped_since_last_bar),
            "peak_equity": self.peak_equity,
            "paused_until": self.paused_until.isoformat() if self.paused_until is not None else None,
            "halted": self.halted,
            "stats": asdict(self.stats),
            "last_bar_time": self.last_bar_time.isoformat() if self.last_bar_time is not None else None,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Sleeve":
        return cls(
            sleeve_id=d["sleeve_id"],
            style=Style(d["style"]),
            initial_capital=float(d["initial_capital"]),
            symbols=list(d["symbols"]),
            cash=float(d["cash"]),
            positions={s: Position(**p) for s, p in d["positions"].items()},
            stops={s: float(v) for s, v in d.get("stops", {}).items()},
            state=dict(d.get("state", {})),
            stopped_since_last_bar=set(d.get("stopped_since_last_bar", [])),
            peak_equity=float(d["peak_equity"]),
            paused_until=pd.Timestamp(d["paused_until"]) if d.get("paused_until") else None,
            halted=bool(d.get("halted", False)),
            stats=SleeveStats(**d.get("stats", {})),
            last_bar_time=pd.Timestamp(d["last_bar_time"]) if d.get("last_bar_time") else None,
        )
