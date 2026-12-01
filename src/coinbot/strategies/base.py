"""Strategy interface shared by the backtester and the live/paper runner.

How a strategy is driven (identical in backtest and live, which is the whole point):

1. ``prepare(frames)`` is called with candle frames for every symbol in
   ``strategy.symbols`` at ``strategy.timeframe``, aligned to one common index. It returns
   the same frames with extra indicator columns. It MUST be causal: the value at row i
   may only depend on rows <= i (use rolling/ewm/shift(+n); never shift(-n)/center=True).
   In a backtest it runs once over the full history; live it runs on a trailing window
   every bar. ``tests`` use :func:`check_prepare_causal` to enforce this.
2. After each bar CLOSES, ``on_bar(ctx)`` is called. ``ctx`` exposes only data up to and
   including that bar, the sleeve's current holdings, and a persistent ``state`` dict.
3. ``on_bar`` returns a :class:`Signal`: target fraction of the sleeve's equity to hold
   in each symbol (long-only spot: 0.0 ... 1.0, sum <= 1.0), plus optional protective
   stop prices. The engine then trades the difference at the NEXT bar's open (backtest)
   or immediately (live), which is ~the same price.
4. Stops: the stops returned by the latest ``on_bar`` stay active until the next
   ``on_bar``. If price trades at/below a stop while the sleeve holds that symbol, the
   engine sells the whole position for that symbol (fill at the stop, or at the open if
   the bar gapped below it) and reports it via ``ctx.stopped`` on the next call. Re-emit
   (or ratchet) the stop every bar to keep it; omit it to remove it.

Strategies are long-only because Coincheck spot has no shorting/leverage.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from coinbot.core.types import Style


@dataclass
class Signal:
    """Target exposure for a sleeve.

    weights: symbol -> fraction of sleeve equity to hold (0..1). Symbols the strategy
        trades but omits are treated as 0 (flat). A per-symbol value of ``None`` means
        "leave this symbol exactly as it is". ``weights=None`` means the same for every
        symbol (no rebalancing trades at all).
    stops: symbol -> protective stop price (JPY). Only meaningful while long.
    note: free text recorded in logs / fills (e.g. "breakout", "rsi<10").
    """

    weights: dict[str, float | None] | None = None
    stops: dict[str, float] = field(default_factory=dict)
    note: str = ""

    @classmethod
    def hold(cls, stops: dict[str, float] | None = None, note: str = "") -> "Signal":
        return cls(weights=None, stops=dict(stops or {}), note=note)

    @classmethod
    def flat(cls, note: str = "") -> "Signal":
        return cls(weights={}, note=note)


class BarContext:
    """Read-only, causal view of the market + the sleeve at one closed bar.

    Fast accessors (``value``/``price``) read numpy arrays and are what strategies should
    use inside ``on_bar``. ``row``/``window`` build pandas objects and are slower.
    """

    def __init__(
        self,
        *,
        i: int,
        index: pd.DatetimeIndex,
        frames: dict[str, pd.DataFrame],
        arrays: dict[str, dict[str, np.ndarray]] | None = None,
        weights: dict[str, float] | None = None,
        entry_price: dict[str, float] | None = None,
        bars_held: dict[str, int] | None = None,
        stopped: set[str] | None = None,
        state: dict[str, Any] | None = None,
    ) -> None:
        self.i = i
        self.index = index
        self._frames = frames
        self._arrays = arrays if arrays is not None else frames_to_arrays(frames)
        self.weights: dict[str, float] = dict(weights or {})
        self.entry_price: dict[str, float] = dict(entry_price or {})
        self.bars_held: dict[str, int] = dict(bars_held or {})
        self.stopped: set[str] = set(stopped or ())
        self.state: dict[str, Any] = state if state is not None else {}

    # -- time -----------------------------------------------------------------
    @property
    def time(self) -> pd.Timestamp:
        """Open time of the bar that just closed."""
        return self.index[self.i]

    @property
    def symbols(self) -> list[str]:
        return list(self._frames)

    # -- fast accessors ---------------------------------------------------------
    def value(self, symbol: str, column: str, lag: int = 0) -> float:
        """Column value at bar i-lag (NaN if out of range or missing)."""
        j = self.i - lag
        if j < 0 or lag < 0:
            return float("nan")
        return float(self._arrays[symbol][column][j])

    def price(self, symbol: str) -> float:
        """Close of the current bar."""
        return self.value(symbol, "close")

    def values(self, symbol: str, column: str, n: int) -> np.ndarray:
        """Last n values of a column ending at bar i (shorter at the start of history)."""
        lo = max(0, self.i - n + 1)
        return self._arrays[symbol][column][lo : self.i + 1]

    # -- convenience (slower) -------------------------------------------------
    def row(self, symbol: str, lag: int = 0) -> pd.Series:
        j = self.i - lag
        if j < 0 or lag < 0:
            raise IndexError("row before start of history")
        return self._frames[symbol].iloc[j]

    def window(self, symbol: str, n: int) -> pd.DataFrame:
        lo = max(0, self.i - n + 1)
        return self._frames[symbol].iloc[lo : self.i + 1]

    def is_long(self, symbol: str, eps: float = 1e-9) -> bool:
        return self.weights.get(symbol, 0.0) > eps


def frames_to_arrays(frames: dict[str, pd.DataFrame]) -> dict[str, dict[str, np.ndarray]]:
    return {
        sym: {col: df[col].to_numpy(dtype=float, na_value=np.nan) for col in df.columns}
        for sym, df in frames.items()
    }


class Strategy(ABC):
    """Base class. Subclasses set the ClassVars and implement ``warmup_bars``/``on_bar``.

    Register concrete strategies with ``@register`` so config files can refer to them by
    ``name``.
    """

    name: ClassVar[str] = ""
    style: ClassVar[Style] = Style.CONSERVATIVE
    default_timeframe: ClassVar[str] = "1h"
    default_symbols: ClassVar[list[str]] = ["btc_jpy"]
    default_params: ClassVar[dict[str, Any]] = {}
    description: ClassVar[str] = ""

    def __init__(
        self,
        symbols: list[str] | None = None,
        timeframe: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> None:
        unknown = set(params or {}) - set(self.default_params)
        if unknown:
            raise ValueError(f"{self.name}: unknown params {sorted(unknown)}")
        self.symbols: list[str] = list(symbols or self.default_symbols)
        self.timeframe: str = timeframe or self.default_timeframe
        self.params: dict[str, Any] = {**self.default_params, **(params or {})}

    @property
    @abstractmethod
    def warmup_bars(self) -> int:
        """Bars of history needed before signals are meaningful."""

    def prepare(self, frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        """Add causal indicator columns. Default: no-op."""
        return frames

    @abstractmethod
    def on_bar(self, ctx: BarContext) -> Signal:
        """Decide target exposure after a bar closes."""

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"{type(self).__name__}(symbols={self.symbols}, tf={self.timeframe}, params={self.params})"


STRATEGY_REGISTRY: dict[str, type[Strategy]] = {}


def register(cls: type[Strategy]) -> type[Strategy]:
    if not cls.name:
        raise ValueError(f"{cls.__name__} must define a non-empty `name`")
    if cls.name in STRATEGY_REGISTRY and STRATEGY_REGISTRY[cls.name] is not cls:
        raise ValueError(f"duplicate strategy name {cls.name!r}")
    STRATEGY_REGISTRY[cls.name] = cls
    return cls


def load_all_strategies() -> dict[str, type[Strategy]]:
    """Import every strategy module so the registry is populated."""
    import importlib
    import pkgutil

    from coinbot.strategies import aggressive, conservative

    for pkg in (conservative, aggressive):
        for mod in pkgutil.iter_modules(pkg.__path__):
            importlib.import_module(f"{pkg.__name__}.{mod.name}")
    return STRATEGY_REGISTRY


def create_strategy(
    name: str,
    symbols: list[str] | None = None,
    timeframe: str | None = None,
    params: dict[str, Any] | None = None,
) -> Strategy:
    reg = load_all_strategies()
    if name not in reg:
        raise KeyError(f"unknown strategy {name!r}; available: {sorted(reg)}")
    return reg[name](symbols=symbols, timeframe=timeframe, params=params)


# ----------------------------------------------------------------------------- testing aids
def align_frames(frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Reindex all symbol frames to the union of their indexes.

    Gaps are left as NaN (a symbol that was not listed yet has NaN rows); strategies must
    treat NaN prices as "not tradable".
    """
    if len(frames) <= 1:
        return dict(frames)
    idx = None
    for df in frames.values():
        idx = df.index if idx is None else idx.union(df.index)
    return {s: df.reindex(idx) for s, df in frames.items()}


def check_prepare_causal(
    strategy: Strategy, frames: dict[str, pd.DataFrame], cuts: list[int] | None = None
) -> None:
    """Raise AssertionError if ``strategy.prepare`` leaks future data.

    For each cut point c, prepare(frames[:c+1]) must equal prepare(full)[:c+1] on row c.
    """
    full = strategy.prepare({s: df.copy() for s, df in frames.items()})
    n = len(next(iter(frames.values())))
    cuts = cuts or sorted({max(1, n // 4), n // 2, (3 * n) // 4, n - 2})
    for c in cuts:
        part = strategy.prepare({s: df.iloc[: c + 1].copy() for s, df in frames.items()})
        for sym in full:
            a = full[sym].iloc[c]
            b = part[sym].iloc[c]
            for col in full[sym].columns:
                va, vb = a[col], b[col]
                if pd.isna(va) and pd.isna(vb):
                    continue
                if not np.isclose(float(va), float(vb), rtol=1e-7, atol=1e-9):
                    raise AssertionError(
                        f"{strategy.name}: column {col!r} for {sym} at row {c} differs "
                        f"(full={va}, truncated={vb}) -> prepare() looks ahead"
                    )
