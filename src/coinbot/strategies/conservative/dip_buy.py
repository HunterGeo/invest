"""Buy statistically large dips inside an uptrend, scale in, sell the reversion (4h)."""

from __future__ import annotations

import math
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from coinbot.core.types import Style
from coinbot.strategies import indicators as ind
from coinbot.strategies.base import BarContext, Signal, Strategy, register
from coinbot.strategies.conservative._common import EPS, bars_per_day, emit, finite


@register
class DipBuy(Strategy):
    """Counter-trend dip ladder that only trades in a long-term uptrend.

    Per symbol:

    - Dip score ``z = log(close / EMA(ema_n)) / (sigma * sqrt(ema_n / 2))`` where
      ``sigma`` is the 30-day std of one-bar log returns, i.e. how many "normal" moves
      below its short EMA the price is. Comparable across coins and vol regimes.
    - Regime: ``close > SMA(regime_days)`` AND that SMA higher than 10 days ago.
      Entries and adds happen only in this regime.
    - Ladder: rungs at ``z < -dip_z``, ``-(dip_z + rung_z)``, ``-(dip_z + 2 rung_z)``;
      each rung reached buys a further third of the symbol's allocation (levels only
      go up during an episode), so deeper dips get more size.
    - Exit (everything): ``z >= 0`` (price back at its EMA: the reversion happened),
      OR ``max_hold`` bars since the first buy, OR close at/below the stop. The stop
      ``first entry - stop_atr * ATR(24)`` is sent to the engine every bar while long.
      After a time or stop exit the symbol is disarmed until ``z >= 0`` again, so a dip
      that turns into a crash is not bought over and over.
    - Allocation: a symbol may use up to ``max_weight`` of the sleeve, limited to what
      the other symbol's open episode leaves free (fixed at the first buy), so the
      weights never sum above 1. The sleeve is in cash most of the time.

    Rationale: in a bull regime sharp multi-hour drops are mostly forced selling
    (liquidations of leveraged longs, stop cascades) rather than information, and they
    retrace within days; in bear or sideways regimes the same drops tend to continue
    (event study on 2019-2024 BTC: +2-4% mean 3-day forward return after a 2-sigma
    dip in the up regime vs. -2 to -4% outside it). Exiting at the EMA harvests the
    snap-back without carrying trend risk, so returns are nearly uncorrelated with
    the trend sleeves.
    """

    name: ClassVar[str] = "dip_buy"
    style: ClassVar[Style] = Style.CONSERVATIVE
    default_timeframe: ClassVar[str] = "4h"
    default_symbols: ClassVar[list[str]] = ["btc_jpy", "eth_jpy"]
    description: ClassVar[str] = "Uptrend-only dip ladder on a vol-normalised EMA deviation, exit at the EMA"
    default_params: ClassVar[dict[str, Any]] = {
        "ema_n": 12,  # anchor EMA (bars; 12 x 4h = 2 days)
        "dip_z": 1.5,  # first rung (dip score below -dip_z)
        "rung_z": 0.75,  # spacing of the next rungs in z units
        "max_hold": 42,  # time exit, bars since the first buy (42 x 4h = 7 days)
        "stop_atr": 6.0,  # stop below the first buy in ATR(24)
        "regime_days": 100,  # uptrend regime SMA (days)
        "max_weight": 0.5,  # max fraction of the sleeve one symbol may use
    }

    LEVELS: ClassVar[int] = 3
    EXIT_Z: ClassVar[float] = 0.0
    VOL_DAYS: ClassVar[int] = 30
    SLOPE_DAYS: ClassVar[int] = 10
    ATR_N: ClassVar[int] = 24
    MIN_ALLOC: ClassVar[float] = 0.1  # skip an entry if less than this is free

    @property
    def warmup_bars(self) -> int:
        b = bars_per_day(self.timeframe)
        return (int(self.params["regime_days"]) + self.SLOPE_DAYS) * b

    def prepare(self, frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        p = self.params
        b = bars_per_day(self.timeframe)
        n = int(p["ema_n"])
        nv = self.VOL_DAYS * b
        out = {}
        for sym, df in frames.items():
            df = df.copy()
            c = df["close"]
            sigma = np.log(c).diff().rolling(nv, min_periods=nv).std()
            df["db_z"] = np.log(c / ind.ema(c, n)) / (sigma * math.sqrt(n / 2.0))
            reg = ind.sma(c, int(p["regime_days"]) * b)
            reg_prev = reg.shift(self.SLOPE_DAYS * b)
            df["db_up"] = ((c > reg) & (reg > reg_prev)).astype(float).where(reg_prev.notna() & c.notna())
            df["db_atr"] = ind.atr(df, self.ATR_N)
            out[sym] = df
        return out

    @staticmethod
    def _flat_state(armed: bool = True) -> dict[str, Any]:
        return {"lvl": 0, "alloc": 0.0, "stop": None, "held": 0, "armed": armed}

    def _rungs(self, z: float) -> int:
        """Number of ladder rungs at or beyond the current dip score."""
        if not finite(z):
            return 0
        p = self.params
        return sum(1 for k in range(self.LEVELS) if z < -(float(p["dip_z"]) + k * float(p["rung_z"])))

    def on_bar(self, ctx: BarContext) -> Signal:
        p = self.params
        book: dict[str, dict[str, Any]] = ctx.state.setdefault("sym", {})
        for s in self.symbols:
            book.setdefault(s, self._flat_state())
        targets: dict[str, float] = {}
        stops: dict[str, float] = {}
        notes: list[str] = []

        for s in self.symbols:
            st = book[s]
            if s in ctx.stopped:  # the engine sold us out at the stop
                st.update(self._flat_state(armed=False))
                notes.append(f"{s}:stopped")

            c = ctx.price(s)
            z = ctx.value(s, "db_z")
            up = ctx.value(s, "db_up") == 1.0
            a = ctx.value(s, "db_atr")
            want = self._rungs(z)

            if st["lvl"] > 0:
                st["held"] += 1
                if not finite(c):
                    pass  # data gap: keep position and stop
                elif c <= float(st["stop"]):
                    st.update(self._flat_state(armed=False))
                    notes.append(f"{s}:stop_close")
                elif finite(z) and z >= self.EXIT_Z:
                    st.update(self._flat_state())
                    notes.append(f"{s}:reverted")
                elif st["held"] >= int(p["max_hold"]):
                    st.update(self._flat_state(armed=False))
                    notes.append(f"{s}:time")
                elif up and want > st["lvl"]:
                    st["lvl"] = want
                    notes.append(f"{s}:add->{want}")
            else:
                if not st["armed"] and finite(z) and z >= self.EXIT_Z:
                    st["armed"] = True
                if st["armed"] and up and want > 0 and finite(c, a):
                    used = sum(float(book[o]["alloc"]) for o in self.symbols if o != s and book[o]["lvl"] > 0)
                    alloc = min(float(p["max_weight"]), 1.0 - used)
                    stop = c - float(p["stop_atr"]) * a
                    if alloc >= self.MIN_ALLOC - EPS and stop > 0.0:
                        st.update(lvl=want, alloc=round(alloc, 6), stop=stop, held=0)
                        notes.append(f"{s}:entry->{want}")

            if st["lvl"] > 0:
                targets[s] = float(st["alloc"]) * st["lvl"] / self.LEVELS
                stops[s] = float(st["stop"])
            else:
                targets[s] = 0.0

        return emit(ctx, self.symbols, targets, stops, " ".join(notes))
