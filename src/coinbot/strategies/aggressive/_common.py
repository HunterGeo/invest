"""Small helpers shared by the aggressive strategies (not a strategy module)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from coinbot.strategies.base import BarContext


def ok(x: float) -> bool:
    """True if ``x`` is a finite number (NaN/inf -> False)."""
    return x is not None and math.isfinite(x)


def epoch_seconds(index: pd.DatetimeIndex) -> np.ndarray:
    """Bar open times as int64 seconds since the Unix epoch (unit-agnostic)."""
    return index.as_unit("s").asi8.astype(np.int64)


def compose_weights(
    ctx: BarContext, symbols: list[str], changes: dict[str, float], keep: list[str]
) -> dict[str, float]:
    """Target weights for a bar on which at least one symbol changes.

    ``changes`` holds the new targets (entries > 0, exits = 0). Symbols in ``keep`` are
    continuing holdings and are pinned at their *current* weight so the engine does not
    churn them. New entries are scaled down together if needed so the sum stays <= 1.
    """
    out: dict[str, float] = {}
    for s in keep:
        if s not in changes:
            out[s] = min(1.0, max(0.0, float(ctx.weights.get(s, 0.0))))
    kept = sum(out.values())
    entries = {s: w for s, w in changes.items() if w > 0}
    want = sum(entries.values())
    room = max(0.0, 1.0 - kept)
    scale = 1.0 if want <= room or want <= 0 else room / want
    for s in symbols:
        if s in changes:
            out[s] = float(changes[s]) * scale if changes[s] > 0 else 0.0
    return out
