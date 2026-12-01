"""Small helpers shared by the conservative strategies (not a strategy module)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
import pandas as pd

from coinbot.core.timeframes import tf_seconds
from coinbot.strategies.base import BarContext, Signal

EPS = 1e-9


def finite(*xs: float | None) -> bool:
    """True if every value is a finite number (None/NaN/inf -> False)."""
    return all(x is not None and math.isfinite(x) for x in xs)


def bars_per_day(timeframe: str) -> int:
    """Number of ``timeframe`` bars in one day (1h -> 24, 4h -> 6, 1d -> 1)."""
    return max(1, 86_400 // tf_seconds(timeframe))


def donchian_state(close: pd.Series, n_entry: int, n_exit: int) -> pd.Series:
    """Causal turtle-style trend state (1.0 = on, 0.0 = off, NaN = warming up).

    Switches ON when the close exceeds the highest close of the previous ``n_entry``
    bars and OFF when it falls below the lowest close of the previous ``n_exit`` bars;
    otherwise it keeps its previous value (hysteresis). Starts OFF. Rows with a NaN
    close or channel (warm-up / not listed yet) are NaN and do not change the state.
    The state only depends on the most recent breakout/breakdown, so a trailing window
    that contains that event reproduces the full-history value.
    """
    hh = close.rolling(n_entry, min_periods=n_entry).max().shift(1).to_numpy(dtype=float)
    ll = close.rolling(n_exit, min_periods=n_exit).min().shift(1).to_numpy(dtype=float)
    cv = close.to_numpy(dtype=float)
    out = np.full(len(cv), np.nan)
    on = 0.0
    for i in range(len(cv)):
        c, h, lo = cv[i], hh[i], ll[i]
        if c != c or h != h or lo != lo:
            continue
        if c > h:
            on = 1.0
        elif c < lo:
            on = 0.0
        out[i] = on
    return pd.Series(out, index=close.index)


def symbol_cap(symbols: Sequence[str]) -> float:
    """Per-symbol share of the sleeve: each symbol is traded as its own 1/N sub-book."""
    return 1.0 / max(1, len(symbols))


def quantize_level(
    raw: float, prev: float, step: float, max_level: float, band: float = 0.25
) -> float:
    """Snap a continuous exposure ``raw`` (fraction of the symbol's allocation) to
    multiples of ``step``, capped at ``max_level``, with hysteresis around ``prev``.

    From flat (``prev <= 0``) it simply floors. While positioned, the level only moves
    once ``raw`` has cleared the next boundary by ``band * step``, so a volatility
    estimate wobbling around a boundary does not trade back and forth.
    """
    if not finite(raw) or raw <= 0.0:
        return 0.0
    if prev <= EPS:
        lvl = math.floor(raw / step + EPS) * step
    else:
        up = math.floor((raw - band * step) / step + EPS) * step
        down = math.floor((raw + band * step) / step + EPS) * step
        lvl = up if up > prev + EPS else (down if down < prev - EPS else prev)
    return float(min(max(lvl, 0.0), max_level))


def emit(
    ctx: BarContext,
    symbols: Sequence[str],
    targets: dict[str, float],
    stops: dict[str, float],
    note: str = "",
    drift_tol: float = 0.2,
) -> Signal:
    """Turn per-symbol targets into a Signal that trades only when something changed.

    - If no symbol's target changed since the last bar, holdings agree with the targets
      (long iff target > 0) and no position has drifted more than ``drift_tol``
      (relative) ABOVE its target, return ``Signal.hold`` so ordinary price drift does
      not cause rebalancing churn (stops are still re-emitted).
    - Otherwise emit explicit weights: changed symbols get their new target (an
      overweight position is trimmed back to it; underweight ones are never topped up
      without a signal), unchanged long symbols are pinned at their *current* weight
      (no trade). If pinned drift leaves too little room, the changed targets are
      scaled down so the sum stays <= 1.

    The last emitted targets are kept in ``ctx.state["_tgt"]``.
    """
    last = ctx.state.get("_tgt") or {}
    tg = {s: max(0.0, float(targets.get(s, 0.0))) for s in symbols}
    changed: list[str] = []
    for s in symbols:
        t = tg[s]
        moved = abs(t - float(last.get(s, 0.0))) > EPS
        tradable = finite(ctx.price(s))
        mismatch = tradable and ((t > EPS) != ctx.is_long(s))
        overweight = tradable and t > EPS and ctx.weights.get(s, 0.0) > t * (1.0 + drift_tol)
        if moved or mismatch or overweight:
            changed.append(s)
    ctx.state["_tgt"] = dict(tg)
    live_stops = {
        s: float(v) for s, v in stops.items() if tg.get(s, 0.0) > EPS and finite(v) and v > 0.0
    }
    if not changed:
        return Signal.hold(stops=live_stops, note=note)

    weights: dict[str, float] = {}
    for s in symbols:
        if s not in changed:
            weights[s] = min(1.0, max(0.0, float(ctx.weights.get(s, 0.0)))) if tg[s] > EPS else 0.0
    room = max(0.0, 1.0 - sum(weights.values()))
    want = sum(tg[s] for s in changed)
    scale = 1.0 if want <= room + EPS else room / want
    for s in changed:
        weights[s] = tg[s] * scale
    return Signal(weights=weights, stops=live_stops, note=note)
