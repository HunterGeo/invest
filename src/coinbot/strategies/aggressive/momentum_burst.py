"""Short-term momentum: ride unusually strong multi-hour moves for a day or two."""

from __future__ import annotations

from typing import Any

import pandas as pd

from coinbot.core.types import Style
from coinbot.strategies import indicators as ind
from coinbot.strategies.aggressive._short import add_atr, add_zscore, bar_number, cap_for, finish, ok
from coinbot.strategies.base import BarContext, Signal, Strategy, register


@register
class MomentumBurst(Strategy):
    """Buy a coin right after an abnormally strong rise, hold it while the move lasts.

    Why
        On 1h-4h horizons crypto trends rather than reverts: in 2019-2024 data, bars after
        a 4h RSI(2) > 90 reading earned clearly more than average while oversold bars did
        not. A burst of buying (news, liquidations of shorts, breakouts) tends to run on
        for hours to days.

    Signal (per symbol, on each closed bar)
        ``z`` = log return over ``lookback`` bars divided by its normal size
        (``vol_days`` rolling per-bar volatility x sqrt(lookback)). Enter when flat,
        ``z`` >= ``z_in``, the close is above EMA(``trend_n``) (0 disables), and the coin
        was not exited during the last ``cooldown`` bars.

    Exit
        - momentum fades: ``z`` < ``z_out``;
        - time stop: held ``hold`` bars;
        - trailing stop: highest high since entry - ``atr_mult`` x ATR(24).

    Status
        Tested 2026-12 and NOT used: it lost money after 2024-07 out of sample (see
        reports/tuning_short_term.md). Kept for research.

    Size
        ``max_weight`` per coin (0 = equal split 1/n); several coins can be held at once.
    """

    name = "momentum_burst"
    style = Style.AGGRESSIVE
    default_timeframe = "1h"
    default_symbols = ["btc_jpy", "eth_jpy", "xrp_jpy", "sol_jpy"]
    default_params: dict[str, Any] = {
        "lookback": 24,  # bars over which the move is measured
        "vol_days": 30,  # days of history for the "normal" per-bar volatility
        "z_in": 2.0,  # enter when the move is this many normal-sized moves
        "z_out": 0.0,  # exit when the move has faded below this
        "trend_n": 0,  # EMA filter on the close (bars); 0 = off
        "hold": 48,  # max bars in a trade
        "atr_mult": 3.0,  # trailing stop distance in ATR(24)
        "cooldown": 6,  # bars to wait after an exit before re-entering the same coin
        "max_weight": 0.0,  # per-coin weight; 0 = 1/len(symbols)
    }
    description = "Short-term momentum: buy abnormally strong multi-hour rises, ATR trailing stop, time stop"

    @property
    def _bars_per_day(self) -> int:
        return max(1, int(86400 // pd.Timedelta(self.timeframe).total_seconds()))

    @property
    def warmup_bars(self) -> int:
        p = self.params
        vol_bars = int(p["vol_days"]) * self._bars_per_day
        return int(max(vol_bars // 2, int(p["lookback"]), int(p["trend_n"]), 48) + 2)

    def prepare(self, frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        p = self.params
        vol_bars = int(p["vol_days"]) * self._bars_per_day
        out = {}
        for sym, df in frames.items():
            df = df.copy()
            add_zscore(df, int(p["lookback"]), vol_bars)
            add_atr(df, 24)
            n = int(p["trend_n"])
            df["ema"] = ind.ema(df["close"], n) if n > 0 else float("nan")
            out[sym] = df
        return out

    def on_bar(self, ctx: BarContext) -> Signal:
        p = self.params
        cap = cap_for(self.symbols, float(p["max_weight"]))
        now = bar_number(ctx, self.timeframe)
        book: dict[str, dict[str, float]] = ctx.state.setdefault("pos", {})
        last_exit: dict[str, int] = ctx.state.setdefault("last_exit", {})
        changes: dict[str, float] = {}
        stops: dict[str, float] = {}
        notes: list[str] = []
        for s in self.symbols:
            if s in ctx.stopped:
                last_exit[s] = now
                notes.append(f"{s}:stopped")
            close, z, atr = ctx.price(s), ctx.value(s, "z"), ctx.value(s, "atr")
            if ctx.is_long(s):
                rec = book.setdefault(s, {"hh": close if ok(close) else 0.0, "stop": 0.0})
                high = ctx.value(s, "high")
                if ok(high):
                    rec["hh"] = max(rec["hh"], high)
                if ok(atr):
                    rec["stop"] = max(rec["stop"], rec["hh"] - float(p["atr_mult"]) * atr)
                held = ctx.bars_held.get(s, 0)
                if (ok(z) and z < float(p["z_out"])) or held >= int(p["hold"]):
                    changes[s] = 0.0
                    book.pop(s, None)
                    last_exit[s] = now
                    notes.append(f"{s}:exit(z={z:.1f},bars={held})" if ok(z) else f"{s}:exit")
                elif rec["stop"] > 0:
                    stops[s] = rec["stop"]
                continue
            book.pop(s, None)
            if not (ok(close) and ok(z) and ok(atr)) or s in ctx.stopped:
                continue
            if now - int(last_exit.get(s, -10**9)) < int(p["cooldown"]):
                continue
            ema = ctx.value(s, "ema")
            if int(p["trend_n"]) > 0 and not (ok(ema) and close > ema):
                continue
            if z >= float(p["z_in"]):
                changes[s] = cap
                stop = close - float(p["atr_mult"]) * atr
                book[s] = {"hh": close, "stop": stop}
                stops[s] = stop
                notes.append(f"{s}:enter(z={z:.1f})")
        return finish(ctx, self.symbols, changes, stops, notes)
