"""Shared plumbing for the short-horizon (1h) strategies: z-scored returns and a per-symbol
book of open trades. Not a strategy module."""

from __future__ import annotations

import numpy as np
import pandas as pd

from coinbot.core.timeframes import tf_seconds
from coinbot.strategies import indicators as ind
from coinbot.strategies.aggressive._common import compose_weights, ok
from coinbot.strategies.base import BarContext, Signal


def add_zscore(df: pd.DataFrame, lookback: int, vol_bars: int, col: str = "z") -> pd.DataFrame:
    """``col`` = log return over ``lookback`` bars / (per-bar vol * sqrt(lookback)).

    The per-bar vol is the rolling std of 1-bar log returns over ``vol_bars`` (causal:
    everything up to and including the current close)."""
    lr = np.log(df["close"]).diff()
    vol = lr.rolling(vol_bars, min_periods=max(10, vol_bars // 2)).std()
    move = np.log(df["close"]).diff(lookback)
    df[col] = move / (vol * np.sqrt(lookback))
    return df


def add_atr(df: pd.DataFrame, n: int) -> pd.DataFrame:
    df["atr"] = ind.atr(df, n)
    return df


def bar_number(ctx: BarContext, timeframe: str) -> int:
    return int(ctx.time.timestamp()) // tf_seconds(timeframe)


def cap_for(symbols: list[str], max_weight: float) -> float:
    return min(1.0, max_weight) if max_weight > 0 else 1.0 / len(symbols)


def finish(ctx: BarContext, symbols: list[str], changes: dict[str, float], stops: dict[str, float], notes: list[str]) -> Signal:
    """Hold if nothing changes; otherwise keep the untouched holdings at their weight."""
    if not changes:
        return Signal.hold(stops, note=" ".join(notes))
    keep = [s for s in symbols if ctx.is_long(s) and s not in changes]
    return Signal(weights=compose_weights(ctx, symbols, changes, keep), stops=stops, note=" ".join(notes))


__all__ = ["add_zscore", "add_atr", "bar_number", "cap_for", "finish", "ok"]
