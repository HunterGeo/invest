"""Seeded synthetic OHLCV generator for tests and demos.

Prices follow a geometric Brownian motion whose drift/volatility can switch between
market regimes (bull / bear / chop) following a Markov chain shared by all symbols (crypto
moves together). Symbols are correlated through a constant-correlation Cholesky factor,
alts get a volatility multiplier, and symbols can be "listed" late (missing or NaN rows
before their listing time) to exercise the engine's handling of ragged histories.

Everything is deterministic for a given ``seed``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from coinbot.core.timeframes import tf_seconds

#: regime name -> (annual drift, annual volatility) of log returns
DEFAULT_REGIMES: dict[str, tuple[float, float]] = {
    "bull": (1.20, 0.55),
    "bear": (-0.90, 0.75),
    "chop": (0.00, 0.40),
}

DEFAULT_START_PRICES: dict[str, float] = {
    "btc_jpy": 5_000_000.0,
    "eth_jpy": 300_000.0,
    "xrp_jpy": 80.0,
    "sol_jpy": 15_000.0,
    "doge_jpy": 20.0,
}


def regime_path(
    n: int,
    step_seconds: float,
    rng: np.random.Generator,
    names: Sequence[str],
    mean_days: float = 60.0,
) -> np.ndarray:
    """Indices into ``names`` for ``n`` steps. Regime durations are geometric with the
    given mean; each switch moves to a different regime chosen uniformly."""
    k = len(names)
    out = np.empty(n, dtype=np.int64)
    if k == 1:
        out[:] = 0
        return out
    mean_steps = max(1.0, mean_days * 86400.0 / step_seconds)
    pos = 0
    cur = int(rng.integers(k))
    while pos < n:
        dur = int(rng.geometric(1.0 / mean_steps))
        out[pos : pos + dur] = cur
        pos += dur
        cur = (cur + 1 + int(rng.integers(k - 1))) % k
    return out


def synthetic_universe(
    symbols: Sequence[str] = ("btc_jpy", "eth_jpy"),
    start: str | pd.Timestamp = "2020-01-01",
    periods: int = 24 * 365,
    freq: str = "1h",
    seed: int = 0,
    *,
    s0: Mapping[str, float] | None = None,
    mu: float = 0.30,
    sigma: float = 0.60,
    corr: float = 0.7,
    vol_mult: Mapping[str, float] | None = None,
    regimes: bool | Mapping[str, tuple[float, float]] = False,
    mean_regime_days: float = 60.0,
    listings: Mapping[str, str | pd.Timestamp] | None = None,
    missing: str = "drop",
    gap_prob: float = 0.0,
    gap_sigma: float = 0.02,
    wick: float = 0.6,
    return_regimes: bool = False,
) -> dict[str, pd.DataFrame] | tuple[dict[str, pd.DataFrame], pd.Series]:
    """Generate correlated OHLCV frames (UTC bar-open index named ``time``).

    Parameters
    ----------
    symbols, start, periods, freq: shape of the output (same index for every symbol
        before listing adjustments).
    s0: starting price per symbol (defaults to plausible JPY prices).
    mu, sigma: annual drift/vol of log returns when ``regimes`` is False.
    corr: pairwise correlation of the return shocks.
    vol_mult: per-symbol volatility multiplier (default 1.0 for btc, 1.3 for others).
    regimes: False -> constant (mu, sigma); True -> :data:`DEFAULT_REGIMES`; or a mapping
        name -> (mu, sigma). Regimes switch with mean duration ``mean_regime_days``.
    listings: symbol -> listing time; bars before it are dropped (``missing="drop"``) or
        kept as all-NaN rows (``missing="nan"``).
    gap_prob, gap_sigma: probability per bar of an opening gap (open != previous close)
        with log-size ~ N(0, gap_sigma). Useful to exercise gap-through stops.
    wick: high/low extension as a multiple of the per-bar volatility.
    return_regimes: also return the regime label Series.
    """
    if missing not in ("drop", "nan"):
        raise ValueError("missing must be 'drop' or 'nan'")
    rng = np.random.default_rng(seed)
    symbols = list(symbols)
    m = len(symbols)
    n = int(periods)
    step = float(tf_seconds(freq))
    dt = step / (365.0 * 86400.0)
    t0 = pd.Timestamp(start)
    t0 = t0.tz_localize("UTC") if t0.tzinfo is None else t0.tz_convert("UTC")
    index = pd.date_range(t0, periods=n, freq=pd.Timedelta(seconds=step), name="time")

    # regime-dependent drift / vol
    if regimes:
        table = dict(DEFAULT_REGIMES if regimes is True else regimes)
        names = list(table)
        path = regime_path(n, step, rng, names, mean_regime_days)
        mu_t = np.array([table[k][0] for k in names])[path]
        sig_t = np.array([table[k][1] for k in names])[path]
        labels = pd.Series(np.array(names, dtype=object)[path], index=index, name="regime")
    else:
        mu_t = np.full(n, float(mu))
        sig_t = np.full(n, float(sigma))
        labels = pd.Series(np.full(n, "const", dtype=object), index=index, name="regime")

    # correlated shocks
    c = np.full((m, m), float(corr))
    np.fill_diagonal(c, 1.0)
    chol = np.linalg.cholesky(c)
    z = rng.standard_normal((n, m)) @ chol.T

    s0 = {**DEFAULT_START_PRICES, **dict(s0 or {})}
    vol_mult = dict(vol_mult or {})
    frames: dict[str, pd.DataFrame] = {}
    for j, sym in enumerate(symbols):
        vm = vol_mult.get(sym, 1.0 if sym.startswith("btc") else 1.3)
        sg = sig_t * vm
        ret = (mu_t - 0.5 * sg * sg) * dt + sg * np.sqrt(dt) * z[:, j]
        gap = np.zeros(n)
        if gap_prob > 0:
            hit = rng.random(n) < gap_prob
            gap[hit] = rng.normal(0.0, gap_sigma, int(hit.sum()))
        gap[0] = 0.0
        p0 = float(s0.get(sym, 1000.0))
        log_close = np.log(p0) + np.cumsum(gap + ret)
        close = np.exp(log_close)
        open_ = np.exp(np.concatenate([[np.log(p0)], log_close[:-1]]) + gap)
        bar_sig = sg * np.sqrt(dt)
        hi = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0.0, 1.0, n)) * bar_sig * wick)
        lo = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0.0, 1.0, n)) * bar_sig * wick)
        vol = rng.lognormal(mean=0.0, sigma=0.5, size=n) * 1e6 / p0
        df = pd.DataFrame(
            {"open": open_, "high": hi, "low": lo, "close": close, "volume": vol}, index=index
        )
        frames[sym] = df

    for sym, when in dict(listings or {}).items():
        if sym not in frames:
            continue
        t = pd.Timestamp(when)
        t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
        df = frames[sym]
        if missing == "drop":
            frames[sym] = df[df.index >= t].copy()
        else:
            df = df.copy()
            df.loc[df.index < t, :] = np.nan
            frames[sym] = df

    if return_regimes:
        return frames, labels
    return frames


def ohlcv_from_closes(
    closes: Sequence[float] | np.ndarray,
    start: str = "2024-01-01",
    freq: str = "1h",
    *,
    opens: Sequence[float] | np.ndarray | None = None,
    highs: Sequence[float] | np.ndarray | None = None,
    lows: Sequence[float] | np.ndarray | None = None,
) -> pd.DataFrame:
    """Deterministic frame from explicit prices (open defaults to the previous close,
    high/low default to max/min of open and close). Handy for exact-number tests."""
    c = np.asarray(closes, dtype=float)
    o = np.asarray(opens, dtype=float) if opens is not None else np.concatenate([[c[0]], c[:-1]])
    h = np.asarray(highs, dtype=float) if highs is not None else np.maximum(o, c)
    lo = np.asarray(lows, dtype=float) if lows is not None else np.minimum(o, c)
    t0 = pd.Timestamp(start)
    t0 = t0.tz_localize("UTC") if t0.tzinfo is None else t0.tz_convert("UTC")
    idx = pd.date_range(t0, periods=len(c), freq=pd.Timedelta(seconds=tf_seconds(freq)), name="time")
    return pd.DataFrame({"open": o, "high": h, "low": lo, "close": c, "volume": np.ones(len(c))}, index=idx)
