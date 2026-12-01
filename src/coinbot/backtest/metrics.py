"""Performance metrics from an equity curve and a fill list.

Conventions
-----------
- Equity timestamps are *mark times*: the moment the value is known (the engine marks at
  each bar's CLOSE time). Daily/monthly closes therefore take the last value with
  timestamp <= midnight (the index is shifted by -1ns before resampling).
- Ratio metrics use daily returns (rf = 0), annualised with 365 days (crypto is 24/7).
- Round trips are paired flat-to-flat per (sleeve, symbol): a trip starts when the
  position goes from 0 to > 0 and ends when it returns to 0. Partial adds/reductions in
  between belong to the trip. Trip return = net sell proceeds / gross buy cost - 1
  (fees included on both sides). Trips still open at the end are not counted.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from coinbot.core.types import Fill, Side

DAYS_PER_YEAR = 365.0
_NS = pd.Timedelta(1, "ns")

METRIC_KEYS = [
    "total_return",
    "cagr",
    "ann_vol",
    "sharpe",
    "sortino",
    "max_drawdown",
    "max_dd_duration_days",
    "calmar",
    "exposure",
    "num_round_trips",
    "win_rate",
    "profit_factor",
    "avg_trade_return",
    "avg_hold_hours",
    "fees_paid",
    "turnover",
    "num_fills",
    "final_equity",
    "days",
]


# ----------------------------------------------------------------------------- resampling
def _clean(equity: pd.Series) -> pd.Series:
    s = pd.Series(equity, dtype=float).dropna()
    if not s.index.is_monotonic_increasing:
        s = s.sort_index()
    return s


def period_closes(equity: pd.Series, rule: str = "1D") -> pd.Series:
    """Last equity value of each period (mark-time convention, see module doc)."""
    s = _clean(equity)
    if s.empty:
        return s
    shifted = s.copy()
    shifted.index = pd.DatetimeIndex(s.index).as_unit("ns") - _NS
    out = shifted.resample(rule).last()
    # pandas may append an empty bucket after the last point (end-anchored rules) -> trim
    return out.loc[: out.last_valid_index()].ffill()


def _period_returns(equity: pd.Series, rule: str) -> pd.Series:
    s = _clean(equity)
    if len(s) < 2:
        return pd.Series(dtype=float)
    closes = period_closes(s, rule)
    vals = closes.to_numpy(dtype=float)
    prev = np.concatenate([[float(s.iloc[0])], vals[:-1]])
    with np.errstate(divide="ignore", invalid="ignore"):
        rets = np.where(prev > 0, vals / prev - 1.0, np.nan)
    out = pd.Series(rets, index=closes.index)
    # If the series starts exactly on a period boundary, the first bucket holds only the
    # starting value (it is the "previous close") -> drop its 0 return.
    t0 = s.index[0]
    if rule == "ME":
        first_bucket_only_start = t0 == t0.normalize() and t0.day == 1
    else:  # daily
        first_bucket_only_start = t0 == t0.normalize()
    if first_bucket_only_start and len(out) > 1:
        out = out.iloc[1:]
    return out.dropna()


def daily_returns(equity: pd.Series) -> pd.Series:
    return _period_returns(equity, "1D")


def monthly_returns(equity: pd.Series) -> pd.DataFrame:
    """Year x month table of returns (columns 1..12 plus ``Year`` = compounded)."""
    rets = _period_returns(equity, "ME")
    cols = list(range(1, 13))
    if rets.empty:
        return pd.DataFrame(columns=[*cols, "Year"], dtype=float)
    df = pd.DataFrame({"year": rets.index.year, "month": rets.index.month, "r": rets.to_numpy()})
    table = df.pivot_table(index="year", columns="month", values="r", aggfunc="first")
    table = table.reindex(columns=cols)
    table["Year"] = df.groupby("year")["r"].apply(lambda r: float(np.prod(1.0 + r.to_numpy()) - 1.0))
    table.index.name = "year"
    table.columns.name = None
    return table


# ----------------------------------------------------------------------------- drawdowns
def drawdown_series(equity: pd.Series) -> pd.Series:
    """Drawdown from running peak as a positive fraction (0 at new highs)."""
    s = _clean(equity)
    if s.empty:
        return s
    peak = s.cummax()
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = 1.0 - s / peak
    return dd.where(peak > 0, 0.0)


def max_drawdown(equity: pd.Series) -> float:
    dd = drawdown_series(equity)
    return float(dd.max()) if len(dd) else math.nan


def max_drawdown_duration_days(equity: pd.Series) -> float:
    """Longest time (days) from a peak until equity regained it (or until the end)."""
    s = _clean(equity)
    if len(s) < 2:
        return 0.0
    v = s.to_numpy(dtype=float)
    t = pd.DatetimeIndex(s.index).as_unit("ns").asi8
    peak = np.maximum.accumulate(v)
    at_peak = v >= peak * (1.0 - 1e-12)
    idx = np.arange(len(v))
    last_peak = np.maximum.accumulate(np.where(at_peak, idx, 0))
    best = 0
    # recoveries: at_peak[i] and not at_peak[i-1]
    rec = np.nonzero(at_peak[1:] & ~at_peak[:-1])[0] + 1
    if len(rec):
        best = int(np.max(t[rec] - t[last_peak[rec - 1]]))
    if not at_peak[-1]:
        best = max(best, int(t[-1] - t[last_peak[-1]]))
    return best / 86_400e9


# ----------------------------------------------------------------------------- trades
def _fill_key(f: Fill) -> tuple[str, str]:
    return (f.sleeve, f.symbol)


def round_trips(fills: Iterable[Fill]) -> pd.DataFrame:
    """Pair fills flat-to-flat per (sleeve, symbol). One row per closed trip."""
    open_: dict[tuple[str, str], dict[str, Any]] = {}
    rows: list[dict[str, Any]] = []
    for f in sorted(fills, key=lambda x: pd.Timestamp(x.time)):  # stable
        key = _fill_key(f)
        st = open_.get(key)
        if f.side == Side.BUY:
            if st is None:
                st = {"entry_time": f.time, "qty": 0.0, "max_qty": 0.0, "cost": 0.0, "proceeds": 0.0, "fees": 0.0, "n": 0}
                open_[key] = st
            st["qty"] += f.amount
            st["max_qty"] = max(st["max_qty"], st["qty"])
            st["cost"] += f.amount * f.price + f.fee_jpy
            st["fees"] += f.fee_jpy
            st["n"] += 1
        else:
            if st is None:
                continue  # sell without a known entry (e.g. pre-existing holdings)
            amt = min(f.amount, st["qty"])
            frac = amt / f.amount if f.amount > 0 else 0.0
            st["qty"] -= amt
            st["proceeds"] += amt * f.price - f.fee_jpy * frac
            st["fees"] += f.fee_jpy * frac
            st["n"] += 1
            if st["qty"] <= max(1e-10, st["max_qty"] * 1e-9):
                cost = st["cost"]
                pnl = st["proceeds"] - cost
                hold = (pd.Timestamp(f.time) - pd.Timestamp(st["entry_time"])).total_seconds() / 3600.0
                rows.append(
                    {
                        "sleeve": key[0],
                        "symbol": key[1],
                        "entry_time": st["entry_time"],
                        "exit_time": f.time,
                        "hold_hours": hold,
                        "cost": cost,
                        "proceeds": st["proceeds"],
                        "pnl": pnl,
                        "return": pnl / cost if cost > 0 else math.nan,
                        "fees": st["fees"],
                        "n_fills": st["n"],
                        "exit_reason": getattr(f, "reason", ""),
                    }
                )
                del open_[key]
    cols = ["sleeve", "symbol", "entry_time", "exit_time", "hold_hours", "cost", "proceeds", "pnl", "return", "fees", "n_fills", "exit_reason"]
    return pd.DataFrame(rows, columns=cols)


def _position_intervals(fills: Sequence[Fill], t_end: pd.Timestamp) -> list[tuple[int, int]]:
    """[start_ns, end_ns) intervals during which each (sleeve, symbol) held a position."""
    qty: dict[tuple[str, str], float] = {}
    mx: dict[tuple[str, str], float] = {}
    since: dict[tuple[str, str], int] = {}
    out: list[tuple[int, int]] = []
    for f in sorted(fills, key=lambda x: pd.Timestamp(x.time)):
        key = _fill_key(f)
        t = pd.Timestamp(f.time).value
        q = qty.get(key, 0.0)
        if f.side == Side.BUY:
            if q <= 1e-10:
                since[key] = t
                mx[key] = 0.0
            q += f.amount
            mx[key] = max(mx.get(key, 0.0), q)
        else:
            q = max(0.0, q - f.amount)
            if q <= max(1e-10, mx.get(key, 0.0) * 1e-9) and key in since:
                out.append((since.pop(key), t))
                q = 0.0
        qty[key] = q
    for key, t0 in since.items():
        out.append((t0, t_end.value))
    return out


def exposure_from_fills(fills: Sequence[Fill], t0: pd.Timestamp, t1: pd.Timestamp) -> float:
    """Fraction of [t0, t1] during which at least one position was open."""
    span = t1.value - t0.value
    if span <= 0:
        return math.nan
    iv = sorted((max(a, t0.value), min(b, t1.value)) for a, b in _position_intervals(fills, t1))
    covered = 0
    cur_a = cur_b = None
    for a, b in iv:
        if b <= a:
            continue
        if cur_b is None or a > cur_b:
            if cur_b is not None:
                covered += cur_b - cur_a
            cur_a, cur_b = a, b
        else:
            cur_b = max(cur_b, b)
    if cur_b is not None:
        covered += cur_b - cur_a
    return covered / span


# ----------------------------------------------------------------------------- summary
def compute_metrics(
    equity: pd.Series,
    fills: Sequence[Fill] | None = None,
    *,
    exposure: float | None = None,
) -> dict[str, float]:
    """All headline metrics as a flat dict of floats (NaN where undefined).

    ``exposure`` overrides the fill-derived time-in-market (e.g. 1.0 for buy & hold).
    ``turnover`` is annualised two-sided traded notional / average equity.
    """
    fills = list(fills or [])
    out: dict[str, float] = {k: math.nan for k in METRIC_KEYS}
    s = _clean(equity)
    out["num_fills"] = float(len(fills))
    out["fees_paid"] = float(sum(f.fee_jpy for f in fills))
    if len(s) < 2 or not (s.iloc[0] > 0):
        out["final_equity"] = float(s.iloc[-1]) if len(s) else math.nan
        out["num_round_trips"] = 0.0
        return out
    t0, t1 = s.index[0], s.index[-1]
    days = (t1 - t0).total_seconds() / 86400.0
    years = days / DAYS_PER_YEAR
    first, last = float(s.iloc[0]), float(s.iloc[-1])
    out["final_equity"] = last
    out["days"] = days
    out["total_return"] = last / first - 1.0
    if years > 0:
        out["cagr"] = (last / first) ** (1.0 / years) - 1.0 if last > 0 else -1.0

    r = daily_returns(s).to_numpy(dtype=float)
    if len(r) >= 2:
        sd = float(np.std(r, ddof=1))
        mean = float(np.mean(r))
        out["ann_vol"] = sd * math.sqrt(DAYS_PER_YEAR)
        out["sharpe"] = mean / sd * math.sqrt(DAYS_PER_YEAR) if sd > 1e-15 else math.nan
        downside = float(np.sqrt(np.mean(np.minimum(r, 0.0) ** 2)))
        out["sortino"] = mean / downside * math.sqrt(DAYS_PER_YEAR) if downside > 1e-15 else math.nan

    mdd = max_drawdown(s)
    out["max_drawdown"] = mdd
    out["max_dd_duration_days"] = max_drawdown_duration_days(s)
    if mdd > 1e-12 and not math.isnan(out["cagr"]):
        out["calmar"] = out["cagr"] / mdd

    out["exposure"] = float(exposure) if exposure is not None else exposure_from_fills(fills, t0, t1)

    trips = round_trips(fills)
    n = len(trips)
    out["num_round_trips"] = float(n)
    if n:
        pnl = trips["pnl"].to_numpy(dtype=float)
        out["win_rate"] = float(np.mean(pnl > 0))
        gw, gl = float(pnl[pnl > 0].sum()), float(-pnl[pnl < 0].sum())
        out["profit_factor"] = gw / gl if gl > 0 else (math.inf if gw > 0 else math.nan)
        out["avg_trade_return"] = float(trips["return"].mean())
        out["avg_hold_hours"] = float(trips["hold_hours"].mean())

    notional = float(sum(f.amount * f.price for f in fills))
    avg_eq = float(s.mean())
    if years > 0 and avg_eq > 0:
        out["turnover"] = notional / avg_eq / years
    return out


def fills_to_frame(fills: Sequence[Fill]) -> pd.DataFrame:
    cols = ["time", "sleeve", "symbol", "side", "amount", "price", "fee_jpy", "reason", "note"]
    rows = [
        {
            "time": f.time,
            "sleeve": f.sleeve,
            "symbol": f.symbol,
            "side": f.side.value if isinstance(f.side, Side) else str(f.side),
            "amount": f.amount,
            "price": f.price,
            "fee_jpy": f.fee_jpy,
            "reason": f.reason,
            "note": getattr(f, "note", ""),
        }
        for f in fills
    ]
    return pd.DataFrame(rows, columns=cols)
