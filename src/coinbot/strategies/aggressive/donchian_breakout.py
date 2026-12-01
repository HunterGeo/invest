"""Turtle-style Donchian channel breakout (aggressive, long-only)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from coinbot.core.timeframes import bars_per_year
from coinbot.core.types import Style
from coinbot.strategies import indicators as ind
from coinbot.strategies.aggressive._common import compose_weights, ok
from coinbot.strategies.base import BarContext, Signal, Strategy, register

# pyramid add trigger: close >= last fill signal + _ADD_STEP * (atr_mult * ATR), i.e. add
# one unit every time price has advanced half a stop distance since the last unit
_ADD_STEP = 0.5


@register
class DonchianBreakout(Strategy):
    """Turtle-style trend breakout with a chandelier trailing stop.

    Logic
        Classic channel breakout: a close above the highest high of the previous
        ``entry_n`` bars (``indicators.donchian`` excludes the current bar) starts a
        trend trade. Optional filters only let breakouts through in an up-trend
        (close > EMA(``trend_n``)) and/or when trend strength ADX(``atr_n``) >=
        ``adx_min``.

    Entry
        Flat and ``close > dc_upper`` and filters pass and ATR is known.

    Exit
        Close below the lowest low of the previous ``exit_n`` bars (exit_n < entry_n),
        or close at/below the trailing stop.

    Stop
        Chandelier stop = highest high since entry - ``atr_mult`` * ATR(``atr_n``),
        ratchet-only (never lowered), kept in ``ctx.state`` and re-emitted every bar so
        the engine also fires it intrabar.

    Size (with pyramiding)
        Each symbol gets an equal slot of the sleeve (1/len(symbols); 100% for a single
        symbol). With ``target_vol`` > 0 the slot is scaled by
        min(1, target_vol / realised_vol(entry_n)) at entry (set it high, e.g. 0.8-1.0,
        to only de-risk in extreme volatility). The slot is built in ``pyramid`` equal
        units: the breakout buys one unit, and one more unit is added each time the
        close has risen half a stop distance (0.5 * ``atr_mult`` * ATR) above the
        price of the previous unit, until the slot is full. The chandelier stop covers
        the whole position. Apart from these adds, continuing positions are never
        rebalanced (Signal.hold), so there is no churn between entry and exit.

        Why pyramid: most breakouts fail and are stopped out; the few that follow
        through (crypto trends are persistent and fat-tailed) make all the money.
        Starting with a partial position and adding only on confirmation makes the
        failed breakouts cheaper while the confirmed trends still end up at full size.

    Expected behaviour
        Long through sustained up-trends, flat in down-trends and mostly flat in ranges
        (where it pays repeated small whipsaw losses - the price of catching every big
        trend). Low win rate, large winners, deep-ish drawdowns; ~1-2 round trips per
        month per symbol on 4h bars with the defaults.
    """

    name = "donchian_breakout"
    style = Style.AGGRESSIVE
    default_timeframe = "4h"
    default_symbols = ["btc_jpy"]
    default_params: dict[str, Any] = {
        "entry_n": 30,  # breakout channel length (bars; 30 x 4h = 5 days)
        "exit_n": 20,  # exit channel length (bars), < entry_n
        "trend_n": 180,  # EMA trend filter length; 0 disables
        "adx_min": 0.0,  # min ADX(atr_n) to enter; 0 disables
        "atr_n": 20,  # ATR (and ADX) period
        "atr_mult": 7.0,  # chandelier distance in ATRs
        "target_vol": 0.0,  # annualised vol target for sizing; 0 = full slot
        "pyramid": 2,  # units per slot: enter with 1/pyramid, add one per half-stop advance
    }
    description = "Donchian channel breakout with EMA/ADX filter and chandelier ATR stop"

    @property
    def warmup_bars(self) -> int:
        p = self.params
        return int(max(p["entry_n"] + 1, p["exit_n"] + 1, p["trend_n"], 2 * p["atr_n"] + 1))

    def prepare(self, frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        p = self.params
        out: dict[str, pd.DataFrame] = {}
        for sym, df in frames.items():
            df = df.copy()
            close = df["close"]
            _, upper = ind.donchian(df, int(p["entry_n"]))
            lower, _ = ind.donchian(df, int(p["exit_n"]))
            df["dc_upper"] = upper
            df["dc_lower"] = lower
            df["atr"] = ind.atr(df, int(p["atr_n"]))
            nan = pd.Series(np.nan, index=df.index)
            df["trend"] = ind.ema(close, int(p["trend_n"])) if p["trend_n"] > 0 else nan
            df["adx"] = ind.adx(df, int(p["atr_n"])) if p["adx_min"] > 0 else nan
            df["rvol"] = (
                ind.realized_vol(close, int(p["entry_n"]), bars_per_year(self.timeframe))
                if p["target_vol"] > 0
                else nan
            )
            out[sym] = df
        return out

    # ------------------------------------------------------------------ helpers
    def _entry_ok(self, ctx: BarContext, sym: str, close: float) -> bool:
        p = self.params
        upper = ctx.value(sym, "dc_upper")
        atr = ctx.value(sym, "atr")
        if not (ok(upper) and ok(atr) and atr > 0 and close > upper):
            return False
        if p["trend_n"] > 0:
            trend = ctx.value(sym, "trend")
            if not (ok(trend) and close > trend):
                return False
        if p["adx_min"] > 0:
            adx = ctx.value(sym, "adx")
            if not (ok(adx) and adx >= p["adx_min"]):
                return False
        return True

    def _size(self, ctx: BarContext, sym: str) -> float:
        """Full-slot weight for ``sym`` (all pyramid units)."""
        slot = 1.0 / len(self.symbols)
        tv = float(self.params["target_vol"])
        if tv <= 0:
            return slot
        rv = ctx.value(sym, "rvol")
        if not (ok(rv) and rv > 0):
            return 0.0
        return slot * min(1.0, tv / rv)

    # ------------------------------------------------------------------ main
    def on_bar(self, ctx: BarContext) -> Signal:
        p = self.params
        mult = float(p["atr_mult"])
        n_max = max(1, int(p["pyramid"]))
        book: dict[str, dict[str, float]] = ctx.state.setdefault("pos", {})
        changes: dict[str, float] = {}
        keep: list[str] = []
        stops: dict[str, float] = {}
        notes: list[str] = []

        for sym in self.symbols:
            if sym in ctx.stopped:
                book.pop(sym, None)
                notes.append(f"{sym}:stopped")
            close = ctx.price(sym)
            long = ctx.is_long(sym)

            if not ok(close):  # not listed yet / data gap -> cannot trade, keep as is
                if long:
                    keep.append(sym)
                    if sym in book:
                        stops[sym] = book[sym]["stop"]
                else:
                    book.pop(sym, None)
                continue

            if long:
                high = ctx.value(sym, "high")
                atr = ctx.value(sym, "atr")
                rec = book.get(sym)
                if rec is None:  # position without state (e.g. restored) -> rebuild
                    rec = {"hh": float(high if ok(high) else close), "stop": 0.0}
                if ok(high):
                    rec["hh"] = float(max(rec["hh"], high))
                if ok(atr):
                    rec["stop"] = float(max(rec["stop"], rec["hh"] - mult * atr))
                lower = ctx.value(sym, "dc_lower")
                if (ok(lower) and close < lower) or (rec["stop"] > 0 and close <= rec["stop"]):
                    changes[sym] = 0.0
                    book.pop(sym, None)
                    notes.append(f"{sym}:exit")
                    continue
                book[sym] = rec
                if rec["stop"] > 0:
                    stops[sym] = rec["stop"]
                units, n_units = int(rec.get("units", n_max)), n_max
                if units < n_units and ok(atr) and close >= rec.get("last_add", close) + _ADD_STEP * mult * atr:
                    full = float(rec.get("full", self._size(ctx, sym)))
                    cur = float(ctx.weights.get(sym, 0.0))
                    want = full * (units + 1) / n_units
                    rec["units"] = units + 1
                    rec["last_add"] = float(close)
                    if want > cur:
                        changes[sym] = want
                        notes.append(f"{sym}:add{units + 1}")
                        continue
                keep.append(sym)
                continue

            # flat
            book.pop(sym, None)
            if self._entry_ok(ctx, sym, close):
                w = self._size(ctx, sym)
                atr = ctx.value(sym, "atr")
                high = ctx.value(sym, "high")
                hh = float(max(high, close)) if ok(high) else float(close)
                stop = hh - mult * atr
                if w > 0 and stop > 0:
                    changes[sym] = float(w) / n_max
                    book[sym] = {"hh": hh, "stop": float(stop), "units": 1, "last_add": float(close), "full": float(w)}
                    stops[sym] = float(stop)
                    notes.append(f"{sym}:breakout")

        note = ",".join(notes)
        if not changes:
            return Signal.hold(stops, note=note)
        return Signal(weights=compose_weights(ctx, self.symbols, changes, keep), stops=stops, note=note)
