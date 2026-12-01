"""OHLCV frame helpers (no network, no exchange imports — safe to import anywhere)."""

from __future__ import annotations

from typing import Iterable

import pandas as pd

from coinbot.core.types import OHLCV_COLUMNS


def empty_ohlcv() -> pd.DataFrame:
    idx = pd.DatetimeIndex([], tz="UTC", name="time")
    return pd.DataFrame({c: pd.Series(dtype="float64") for c in OHLCV_COLUMNS}, index=idx)


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce to the project convention: UTC ``DatetimeIndex`` named ``time`` (bar OPEN
    time), float columns open/high/low/close/volume, ascending, no duplicate timestamps
    (the LAST occurrence wins, so callers can concat ``[old, new]`` to let new data win)."""
    if df is None or len(df) == 0:
        return empty_ohlcv()
    out = df.loc[:, OHLCV_COLUMNS].astype("float64").copy()
    idx = pd.DatetimeIndex(out.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    out.index = idx.as_unit("ns")
    out.index.name = "time"
    out = out[~out.index.duplicated(keep="last")]
    return out.sort_index()


def ohlcv_from_rows(rows: Iterable[tuple], *, time_unit: str = "s") -> pd.DataFrame:
    """Build a normalized frame from ``(ts, open, high, low, close, volume)`` rows where
    ``ts`` is a unix timestamp in ``time_unit`` ("s" or "ms") and values may be strings."""
    rows = list(rows)
    if not rows:
        return empty_ohlcv()
    df = pd.DataFrame(rows, columns=["ts", *OHLCV_COLUMNS])
    df.index = pd.to_datetime(df.pop("ts").astype("int64"), unit=time_unit, utc=True)
    return normalize_ohlcv(df)


def combine_prefer_last(*frames: pd.DataFrame) -> pd.DataFrame:
    """Union of several OHLCV frames; where timestamps overlap the LATER frame wins."""
    parts = [f for f in frames if f is not None and len(f)]
    if not parts:
        return empty_ohlcv()
    return normalize_ohlcv(pd.concat(parts))


def missing_hours(df: pd.DataFrame, freq: str = "1h") -> int:
    """Number of bars missing between the first and last bar of ``df``."""
    if len(df) < 2:
        return 0
    full = pd.date_range(df.index[0], df.index[-1], freq=freq)
    return int(len(full) - df.index.isin(full).sum())


def gap_summary(df: pd.DataFrame, freq: str = "1h", top: int = 5) -> dict:
    """First/last bar, row count, missing-bar count and the largest gaps."""
    if df.empty:
        return {"rows": 0, "first": None, "last": None, "missing": 0, "largest_gaps": []}
    step = pd.Timedelta(freq)
    d = df.index.to_series().diff()
    gaps = d[d > step].sort_values(ascending=False).head(top)
    return {
        "rows": int(len(df)),
        "first": df.index[0],
        "last": df.index[-1],
        "missing": missing_hours(df, freq),
        "largest_gaps": [(t - g, t, int(g / step) - 1) for t, g in gaps.items()],  # (after, before, n_missing)
    }
