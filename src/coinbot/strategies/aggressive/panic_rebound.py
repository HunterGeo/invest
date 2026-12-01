"""Buy sharp multi-hour sell-offs and sell into the rebound within a day or two."""

from __future__ import annotations

from typing import Any

import pandas as pd

from coinbot.core.types import Style
from coinbot.strategies.aggressive._short import add_atr, add_zscore, bar_number, cap_for, finish, ok
from coinbot.strategies.base import BarContext, Signal, Strategy, register


@register
class PanicRebound(Strategy):
    """Counter-trend: after an abnormally fast drop, buy and take the bounce.

    Why
        Fast crypto sell-offs are often forced selling (liquidation cascades) rather than
        new information, and partly retrace. In 2019-2024 data, after a 4h drop of more
        than ~2 normal-sized moves ETH rose ~0.7% over the next 24h on average versus
        ~0.2% for any 24h. It is one of the few patterns that also trades in bear markets.

    Signal (per symbol, on each closed bar)
        ``z`` = log return over ``drop_bars`` / (``vol_days`` rolling per-bar vol x
        sqrt(drop_bars)). Enter when flat and ``z`` <= -``z_in``; with ``confirm`` = 1 the
        entry bar itself must close above its open (selling has paused). No re-entry on
        the same coin for ``cooldown`` bars after an exit.

    Exit
        - take profit: close >= entry + ``tp_atr`` x ATR at entry (0 disables);
        - time stop: held ``hold`` bars;
        - protective stop: entry - ``stop_atr`` x ATR at entry.

    Status
        Tested 2026-12 and NOT used: it lost money after 2024-07 out of sample (see
        reports/tuning_short_term.md). Kept for research.

    Size
        ``max_weight`` per coin (0 = 1/n).
    """

    name = "panic_rebound"
    style = Style.AGGRESSIVE
    default_timeframe = "1h"
    default_symbols = ["btc_jpy", "eth_jpy", "xrp_jpy", "sol_jpy"]
    default_params: dict[str, Any] = {
        "drop_bars": 4,  # bars over which the drop is measured
        "vol_days": 30,  # days of history for the "normal" per-bar volatility
        "z_in": 2.5,  # enter when the drop is this many normal-sized moves
        "confirm": 0,  # 1 = entry bar must close green
        "hold": 24,  # max bars in a trade
        "tp_atr": 2.0,  # take profit distance in ATR(24); 0 = off
        "stop_atr": 3.0,  # stop distance in ATR(24)
        "cooldown": 12,  # bars to wait after an exit before re-entering the same coin
        "max_weight": 0.0,  # per-coin weight; 0 = 1/len(symbols)
    }
    description = "Counter-trend: buy abnormally fast multi-hour drops, exit on rebound / time / stop"

    @property
    def _bars_per_day(self) -> int:
        return max(1, int(86400 // pd.Timedelta(self.timeframe).total_seconds()))

    @property
    def warmup_bars(self) -> int:
        p = self.params
        return int(max(int(p["vol_days"]) * self._bars_per_day // 2, int(p["drop_bars"]), 48) + 2)

    def prepare(self, frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        p = self.params
        vol_bars = int(p["vol_days"]) * self._bars_per_day
        out = {}
        for sym, df in frames.items():
            df = df.copy()
            add_zscore(df, int(p["drop_bars"]), vol_bars)
            add_atr(df, 24)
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
                rec = book.get(s)
                if rec is None:  # position without a record (e.g. restored state): rebuild
                    if not (ok(close) and ok(atr)):
                        continue
                    rec = book[s] = {"entry": close, "atr": atr}
                held = ctx.bars_held.get(s, 0)
                tp = float(p["tp_atr"])
                hit_tp = tp > 0 and ok(close) and close >= rec["entry"] + tp * rec["atr"]
                if hit_tp or held >= int(p["hold"]):
                    changes[s] = 0.0
                    book.pop(s, None)
                    last_exit[s] = now
                    notes.append(f"{s}:{'take_profit' if hit_tp else 'time'}")
                else:
                    stops[s] = rec["entry"] - float(p["stop_atr"]) * rec["atr"]
                continue
            book.pop(s, None)
            if not (ok(close) and ok(z) and ok(atr)) or s in ctx.stopped:
                continue
            if now - int(last_exit.get(s, -10**9)) < int(p["cooldown"]):
                continue
            if int(p["confirm"]) and not close > ctx.value(s, "open"):
                continue
            if z <= -float(p["z_in"]):
                changes[s] = cap
                book[s] = {"entry": close, "atr": atr}
                stops[s] = close - float(p["stop_atr"]) * atr
                notes.append(f"{s}:enter(z={z:.1f})")
        return finish(ctx, self.symbols, changes, stops, notes)
