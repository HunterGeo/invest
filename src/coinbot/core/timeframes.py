"""Timeframe helpers. Supported timeframes: 1m 5m 15m 30m 1h 2h 4h 6h 12h 1d."""

from __future__ import annotations

import pandas as pd

_TF_SECONDS = {
    "1m": 60,
    "5m": 300,
    "15m": 900,
    "30m": 1800,
    "1h": 3600,
    "2h": 7200,
    "4h": 14400,
    "6h": 21600,
    "12h": 43200,
    "1d": 86400,
}


def tf_seconds(tf: str) -> int:
    try:
        return _TF_SECONDS[tf]
    except KeyError as e:  # pragma: no cover - defensive
        raise ValueError(f"unsupported timeframe {tf!r}; use one of {list(_TF_SECONDS)}") from e


def tf_delta(tf: str) -> pd.Timedelta:
    return pd.Timedelta(seconds=tf_seconds(tf))


def bars_per_year(tf: str) -> float:
    """Crypto trades 24/7, so a year is 365 days of bars."""
    return 365.0 * 86400.0 / tf_seconds(tf)


def resample_ohlcv(df: pd.DataFrame, tf: str) -> pd.DataFrame:
    """Resample a finer OHLCV frame (bar-open-time index, UTC) to timeframe ``tf``.

    Bars are anchored to UTC midnight (so 4h bars open at 00,04,08,... UTC and 1d bars
    open at 00:00 UTC). Incomplete trailing bars ARE included; callers that need only
    closed bars should use :func:`drop_unclosed`.
    """
    if df.empty:
        return df.copy()
    rule = f"{tf_seconds(tf)}s"
    out = df.resample(rule, origin="epoch", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    out = out.dropna(subset=["open", "close"])
    out.index.name = "time"
    return out


def drop_unclosed(df: pd.DataFrame, tf: str, now: pd.Timestamp) -> pd.DataFrame:
    """Drop bars that have not closed yet as of ``now`` (UTC)."""
    if df.empty:
        return df
    return df[df.index + tf_delta(tf) <= now]
