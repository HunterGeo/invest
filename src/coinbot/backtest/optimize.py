"""Parameter search and walk-forward validation.

``strategy`` arguments accept either a registry name (``"trend_ma"``) or a
:class:`~coinbot.strategies.base.Strategy` subclass (handy for tests/notebooks). Every
evaluation is an independent :func:`~coinbot.backtest.engine.run_single` (risk rules off
unless ``risk`` is given). ``n_jobs > 1`` uses a ``ProcessPoolExecutor``; that requires
the strategy class to be importable by the worker processes (registry strategies are).

Robustness, not the single best number, is the point:

- :func:`grid_search` returns every combo's metrics so you can look for a *plateau* of
  good neighbours rather than a lone spike.
- :func:`walk_forward` re-optimises on each train window, scores the chosen params on the
  following unseen test window and stitches the out-of-sample (OOS) equity. Its
  ``stability`` summary reports how often each value was chosen, the share of combos
  with a positive train objective, and the mean objective of the winner's grid
  neighbours relative to the winner (``neighbor_ratio``; ~1 = plateau, ~0 = spike).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import pandas as pd

from coinbot.backtest.engine import run_single
from coinbot.backtest.metrics import compute_metrics
from coinbot.config import CostConfig, RiskConfig
from coinbot.core.types import Fill
from coinbot.strategies.base import Strategy, create_strategy

StrategyRef = str | type[Strategy]


def make_strategy(
    strategy: StrategyRef,
    symbols: list[str] | None = None,
    timeframe: str | None = None,
    params: dict[str, Any] | None = None,
) -> Strategy:
    if isinstance(strategy, str):
        return create_strategy(strategy, symbols, timeframe, params)
    if isinstance(strategy, type) and issubclass(strategy, Strategy):
        return strategy(symbols=symbols, timeframe=timeframe, params=params)
    raise TypeError(f"strategy must be a registry name or Strategy subclass, got {strategy!r}")


def param_combos(param_grid: dict[str, Sequence[Any]]) -> list[dict[str, Any]]:
    keys = list(param_grid)
    return [dict(zip(keys, vals)) for vals in itertools.product(*(list(param_grid[k]) for k in keys))]


def _objective_value(metrics: dict[str, float], objective: str, min_trades: int) -> float:
    if metrics.get("num_round_trips", 0) < min_trades:
        return math.nan
    v = metrics.get(objective, math.nan)
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return math.nan
    return float(v)


# ----------------------------------------------------------------------------- workers
_FRAMES: dict[str, pd.DataFrame] | None = None


def _init_worker(frames: dict[str, pd.DataFrame]) -> None:
    global _FRAMES
    _FRAMES = frames


def _eval_task(task: dict[str, Any], frames: dict[str, pd.DataFrame] | None = None) -> dict[str, Any]:
    frames = frames if frames is not None else _FRAMES
    assert frames is not None
    strat = make_strategy(task["strategy"], task["symbols"], task["timeframe"], task["params"])
    res = run_single(
        strat,
        frames,
        capital=task["capital"],
        costs=task["costs"],
        start=task["start"],
        end=task["end"],
        risk=task["risk"],
    )
    sr = next(iter(res.sleeves.values()))
    return {"metrics": res.metrics, "equity": res.equity if task.get("keep_equity") else None, "fills": sr.fills if task.get("keep_equity") else None}


def _run_tasks(tasks: list[dict[str, Any]], frames: dict[str, pd.DataFrame], n_jobs: int) -> list[dict[str, Any]]:
    if n_jobs <= 1 or len(tasks) <= 1:
        return [_eval_task(t, frames) for t in tasks]
    with ProcessPoolExecutor(max_workers=n_jobs, initializer=_init_worker, initargs=(frames,)) as ex:
        return list(ex.map(_eval_task, tasks, chunksize=max(1, len(tasks) // (4 * n_jobs))))


# ----------------------------------------------------------------------------- grid search
def grid_search(
    strategy: StrategyRef,
    base_frames: dict[str, pd.DataFrame],
    param_grid: dict[str, Sequence[Any]],
    symbols: list[str] | None = None,
    timeframe: str | None = None,
    start: Any = None,
    end: Any = None,
    objective: str = "calmar",
    costs: CostConfig | None = None,
    *,
    capital: float = 1_000_000.0,
    risk: RiskConfig | None = None,
    n_jobs: int = 1,
    min_trades: int = 0,
) -> pd.DataFrame:
    """Backtest every combination of ``param_grid`` on [start, end).

    Returns one row per combo: the params, ``objective`` (NaN if fewer than
    ``min_trades`` round trips), ``combo`` (position in the product order, used for
    neighbour analysis) and every metric; sorted best-first (NaN last).
    """
    combos = param_combos(param_grid)
    tasks = [
        {
            "strategy": strategy,
            "symbols": symbols,
            "timeframe": timeframe,
            "params": p,
            "capital": capital,
            "costs": costs or CostConfig(),
            "start": start,
            "end": end,
            "risk": risk,
        }
        for p in combos
    ]
    outs = _run_tasks(tasks, base_frames, n_jobs)
    rows = []
    for i, (p, o) in enumerate(zip(combos, outs)):
        m = o["metrics"]
        rows.append({**p, "combo": i, "objective": _objective_value(m, objective, min_trades), **m})
    df = pd.DataFrame(rows)
    return df.sort_values("objective", ascending=False, na_position="last", kind="stable").reset_index(drop=True)


def neighbor_ratio(grid: pd.DataFrame, param_grid: dict[str, Sequence[Any]], best_combo: int) -> float:
    """Mean objective of the grid neighbours (one step along one parameter) of
    ``best_combo`` divided by its own objective. NaN if undefined (best <= 0 or no
    neighbours). Missing (NaN) neighbour objectives count as 0."""
    keys = list(param_grid)
    sizes = [len(param_grid[k]) for k in keys]
    by_combo = grid.set_index("combo")["objective"]
    best = by_combo.get(best_combo, math.nan)
    if not (best > 0):
        return math.nan
    pos = list(np.unravel_index(best_combo, sizes)) if sizes else []
    vals = []
    for d in range(len(keys)):
        for step in (-1, 1):
            q = list(pos)
            q[d] += step
            if 0 <= q[d] < sizes[d]:
                c = int(np.ravel_multi_index(q, sizes))
                v = by_combo.get(c, math.nan)
                vals.append(0.0 if v is None or math.isnan(v) else float(v))
    if not vals:
        return math.nan
    return float(np.mean(vals)) / best


# ----------------------------------------------------------------------------- walk-forward
@dataclass
class WalkForwardResult:
    folds: pd.DataFrame  # one row per fold: windows, chosen params, train objective, test metrics
    oos_equity: pd.Series  # stitched out-of-sample equity (starts at capital)
    oos_metrics: dict[str, float]
    stability: dict[str, Any]
    grids: list[pd.DataFrame] = field(default_factory=list)  # train grid per fold
    oos_fills: list[Fill] = field(default_factory=list)

    def summary(self) -> str:
        m = self.oos_metrics
        st = self.stability
        lines = [
            f"Walk-forward: {len(self.folds)} folds, OOS CAGR {m.get('cagr', math.nan):.1%}, "
            f"MaxDD {m.get('max_drawdown', math.nan):.1%}, Sharpe {m.get('sharpe', math.nan):.2f}, "
            f"Calmar {m.get('calmar', math.nan):.2f}, trades {m.get('num_round_trips', 0):.0f}",
            f"  positive-train share (mean): {st.get('positive_share_mean', math.nan):.0%}   "
            f"neighbour ratio (mean): {st.get('neighbor_ratio_mean', math.nan):.2f}   "
            f"WF efficiency: {st.get('wf_efficiency', math.nan):.2f}",
        ]
        for p, counts in st.get("param_counts", {}).items():
            lines.append(f"  {p}: " + ", ".join(f"{v}x{c}" for v, c in counts.items()))
        return "\n".join(lines)


def _bounds(frames: dict[str, pd.DataFrame], symbols: Sequence[str]) -> tuple[pd.Timestamp, pd.Timestamp]:
    lo, hi = None, None
    for s in symbols:
        df = frames[s].dropna(subset=["open", "close"])
        if df.empty:
            continue
        a, b = df.index[0], df.index[-1] + pd.Timedelta(hours=1)
        lo = a if lo is None else min(lo, a)
        hi = b if hi is None else max(hi, b)
    if lo is None:
        raise ValueError("no data")
    lo = lo.tz_localize("UTC") if lo.tzinfo is None else lo
    hi = hi.tz_localize("UTC") if hi.tzinfo is None else hi
    return lo, hi


def _utc(t: Any) -> pd.Timestamp | None:
    if t is None:
        return None
    t = pd.Timestamp(t)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def walk_forward(
    strategy: StrategyRef,
    base_frames: dict[str, pd.DataFrame],
    param_grid: dict[str, Sequence[Any]],
    train_days: float,
    test_days: float,
    *,
    symbols: list[str] | None = None,
    timeframe: str | None = None,
    start: Any = None,
    end: Any = None,
    anchored: bool = False,
    objective: str = "calmar",
    costs: CostConfig | None = None,
    capital: float = 1_000_000.0,
    risk: RiskConfig | None = None,
    n_jobs: int = 1,
    min_trades: int = 0,
    min_test_days: float = 1.0,
) -> WalkForwardResult:
    """Rolling (or ``anchored``) walk-forward optimisation.

    Folds: the first test window starts ``train_days`` after ``start`` (default: first
    data); test windows of ``test_days`` follow back to back until ``end``. Each fold
    picks the best combo on its train window ([test_start - train_days, test_start), or
    [start, test_start) when anchored) and runs it, starting flat, on the test window.
    Data before each window is used only as indicator warm-up. Fold equities are chained
    (each fold continues from the previous fold's final value), i.e. positions are
    implicitly closed at mark and re-opened at the next fold boundary.
    """
    probe = make_strategy(strategy, symbols, timeframe, None)
    syms = list(probe.symbols)
    lo, hi = _bounds(base_frames, syms)
    t_first = _utc(start) or lo
    t_last = _utc(end) or hi
    train = pd.Timedelta(days=train_days)
    test = pd.Timedelta(days=test_days)
    costs = costs or CostConfig()

    folds = []
    grids: list[pd.DataFrame] = []
    pieces: list[pd.Series] = []
    oos_fills: list[Fill] = []
    pos_shares: list[float] = []
    nb_ratios: list[float] = []
    train_obj: list[float] = []
    test_obj: list[float] = []
    train_cagr: list[float] = []
    counts: dict[str, dict[Any, int]] = {k: {v: 0 for v in vals} for k, vals in param_grid.items()}
    combos = param_combos(param_grid)

    test_start = t_first + train
    fold = 0
    while test_start < t_last:
        test_end = min(test_start + test, t_last)
        if (test_end - test_start) < pd.Timedelta(days=min_test_days):
            break
        train_start = t_first if anchored else test_start - train
        grid = grid_search(
            strategy, base_frames, param_grid, symbols=syms, timeframe=probe.timeframe,
            start=train_start, end=test_start, objective=objective, costs=costs,
            capital=capital, risk=risk, n_jobs=n_jobs, min_trades=min_trades,
        )
        grids.append(grid)
        valid = grid["objective"].notna()
        pos_shares.append(float((grid["objective"] > 0).mean()) if len(grid) else math.nan)
        if valid.any():
            best_row = grid.loc[valid].iloc[0]
        else:
            best_row = grid.iloc[0]
        best_params = dict(combos[int(best_row["combo"])])  # original python values
        for k, v in best_params.items():
            counts[k][v] = counts[k].get(v, 0) + 1
        nb_ratios.append(neighbor_ratio(grid, param_grid, int(best_row["combo"])))

        task = {
            "strategy": strategy, "symbols": syms, "timeframe": probe.timeframe, "params": best_params,
            "capital": capital, "costs": costs, "start": test_start, "end": test_end, "risk": risk,
            "keep_equity": True,
        }
        out = _eval_task(task, base_frames)
        eq: pd.Series = out["equity"]
        tm = out["metrics"]
        scale = (pieces[-1].iloc[-1] / capital) if pieces else 1.0
        piece = eq * scale
        if pieces:
            piece = piece.iloc[1:]  # first mark == previous fold's last mark time
        pieces.append(piece)
        oos_fills += [replace(f, sleeve=f"{f.sleeve}#fold{fold}") for f in out["fills"]]
        t_obj = float(best_row["objective"]) if pd.notna(best_row["objective"]) else math.nan
        train_obj.append(t_obj)
        train_cagr.append(float(best_row.get("cagr", math.nan)))
        test_obj.append(_objective_value(tm, objective, 0))
        folds.append(
            {
                "fold": fold,
                "train_start": train_start,
                "train_end": test_start,
                "test_start": test_start,
                "test_end": test_end,
                **{f"param_{k}": v for k, v in best_params.items()},
                "train_objective": t_obj,
                "train_cagr": float(best_row.get("cagr", math.nan)),
                "positive_share": pos_shares[-1],
                "neighbor_ratio": nb_ratios[-1],
                "test_objective": test_obj[-1],
                "test_return": tm.get("total_return", math.nan),
                "test_cagr": tm.get("cagr", math.nan),
                "test_max_drawdown": tm.get("max_drawdown", math.nan),
                "test_sharpe": tm.get("sharpe", math.nan),
                "test_trades": tm.get("num_round_trips", 0.0),
            }
        )
        fold += 1
        test_start = test_end

    if not pieces:
        raise ValueError("no walk-forward folds fit in the data window; reduce train_days/test_days")
    oos = pd.concat(pieces)
    oos.name = "oos_equity"
    oos_metrics = compute_metrics(oos, oos_fills)
    mean_train_cagr = float(np.nanmean(train_cagr)) if np.isfinite(train_cagr).any() else math.nan
    stability = {
        "param_counts": {k: {v: c for v, c in d.items() if c} for k, d in counts.items()},
        "positive_share": pos_shares,
        "positive_share_mean": float(np.nanmean(pos_shares)) if pos_shares else math.nan,
        "neighbor_ratio": nb_ratios,
        "neighbor_ratio_mean": float(np.nanmean(nb_ratios)) if np.isfinite(nb_ratios).any() else math.nan,
        "train_objective_mean": float(np.nanmean(train_obj)) if np.isfinite(train_obj).any() else math.nan,
        "test_objective_mean": float(np.nanmean(test_obj)) if np.isfinite(test_obj).any() else math.nan,
        # annualised OOS return / mean annualised in-sample return of the chosen params
        "wf_efficiency": (
            oos_metrics["cagr"] / mean_train_cagr
            if mean_train_cagr and math.isfinite(mean_train_cagr) and mean_train_cagr > 0
            else math.nan
        ),
    }
    return WalkForwardResult(
        folds=pd.DataFrame(folds),
        oos_equity=oos,
        oos_metrics=oos_metrics,
        stability=stability,
        grids=grids,
        oos_fills=oos_fills,
    )

