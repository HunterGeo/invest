"""Tiny reference driver for unit-testing strategies in isolation.

This is NOT the backtester (see ``coinbot.backtest``): it fills orders instantly at the
signal bar's close with an optional flat fee and checks stops against the next bars'
lows. It is only meant to let strategy tests exercise ``prepare``/``on_bar`` end to end
on synthetic data and to validate the Signal contract.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from coinbot.core.types import Side
from coinbot.portfolio.sleeve import Sleeve
from coinbot.strategies.base import BarContext, Signal, Strategy, align_frames, frames_to_arrays


def validate_signal(strategy: Strategy, sig: Signal) -> None:
    assert isinstance(sig, Signal), f"{strategy.name}: on_bar must return Signal, got {type(sig)}"
    if sig.weights is not None:
        total = 0.0
        for sym, w in sig.weights.items():
            assert sym in strategy.symbols, f"{strategy.name}: weight for unknown symbol {sym}"
            if w is None:  # "leave this symbol as it is"
                continue
            assert not math.isnan(w), f"{strategy.name}: NaN weight for {sym}"
            assert -1e-9 <= w <= 1.0 + 1e-9, f"{strategy.name}: weight {sym}={w} outside [0,1]"
            total += w
        assert total <= 1.0 + 1e-6, f"{strategy.name}: weights sum {total} > 1"
    for sym, st in sig.stops.items():
        assert sym in strategy.symbols, f"{strategy.name}: stop for unknown symbol {sym}"
        assert st > 0 and not math.isnan(st), f"{strategy.name}: bad stop {sym}={st}"


def drive(
    strategy: Strategy,
    frames: dict[str, pd.DataFrame],
    capital: float = 1_000_000.0,
    fee: float = 0.0,
) -> pd.DataFrame:
    """Run a strategy bar by bar. Returns a frame indexed by bar time with columns
    ``equity``, ``w_<symbol>`` (weight after trading), ``note`` and ``stopped``."""
    frames = align_frames({s: frames[s] for s in strategy.symbols})
    prepared = strategy.prepare({s: df.copy() for s, df in frames.items()})
    arrays = frames_to_arrays(prepared)
    index = next(iter(prepared.values())).index
    sleeve = Sleeve("test", strategy.style, capital, list(strategy.symbols))
    rows = []
    for i in range(len(index)):
        closes = {s: arrays[s]["close"][i] for s in strategy.symbols}
        stopped_now = []
        # stops placed after the previous bar are live during this bar
        for s in strategy.symbols:
            o, lo = arrays[s]["open"][i], arrays[s]["low"][i]
            if np.isnan(o) or np.isnan(lo):
                continue
            px = sleeve.stop_fill_price(s, o, lo)
            if px is not None:
                q = sleeve.qty(s)
                sleeve.apply_fill(s, Side.SELL, q, px, q * px * fee)
                sleeve.stopped_since_last_bar.add(s)
                stopped_now.append(s)
        sleeve.on_bar_closed(index[i])
        ctx = BarContext(
            i=i,
            index=index,
            frames=prepared,
            arrays=arrays,
            weights=sleeve.weights(closes),
            entry_price=sleeve.entry_prices(),
            bars_held=sleeve.bars_held(),
            stopped=sleeve.stopped_since_last_bar,
            state=sleeve.state,
        )
        sig = strategy.on_bar(ctx)
        validate_signal(strategy, sig)
        json.dumps(sleeve.state, allow_nan=False)  # state must stay JSON-serialisable for live persistence
        sleeve.stopped_since_last_bar = set()
        deltas = sleeve.target_deltas(sig.weights, closes, fee)
        for s, d in sorted(deltas.items(), key=lambda kv: kv[1]):  # sells first
            px = closes[s]
            side = Side.BUY if d > 0 else Side.SELL
            sleeve.apply_fill(s, side, abs(d), px, abs(d) * px * fee)
        sleeve.stops = {s: v for s, v in sig.stops.items() if sleeve.positions[s].is_open}
        row = {"time": index[i], "equity": sleeve.equity(closes), "note": sig.note, "stopped": ",".join(stopped_now)}
        w = sleeve.weights(closes)
        for s in strategy.symbols:
            row[f"w_{s}"] = w.get(s, 0.0)
        rows.append(row)
    return pd.DataFrame(rows).set_index("time")


def synthetic_ohlcv(
    closes: np.ndarray | list[float],
    start: str = "2022-01-01",
    freq: str = "1h",
    wick: float = 0.003,
    seed: int = 0,
) -> pd.DataFrame:
    """Build a plausible OHLCV frame from a close path (open = previous close)."""
    rng = np.random.default_rng(seed)
    c = np.asarray(closes, dtype=float)
    o = np.concatenate([[c[0]], c[:-1]])
    hi = np.maximum(o, c) * (1 + np.abs(rng.normal(0, wick, len(c))))
    lo = np.minimum(o, c) * (1 - np.abs(rng.normal(0, wick, len(c))))
    vol = rng.uniform(1, 10, len(c))
    idx = pd.date_range(start, periods=len(c), freq=freq, tz="UTC", name="time")
    return pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c, "volume": vol}, index=idx)
