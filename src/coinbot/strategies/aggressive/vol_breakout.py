"""Larry Williams volatility breakout with momentum carry (aggressive, long-only)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from coinbot.core.timeframes import tf_seconds
from coinbot.core.types import Style
from coinbot.strategies.aggressive._common import compose_weights, epoch_seconds, ok
from coinbot.strategies.base import BarContext, Signal, Strategy, register

_DAY = 86400
# a completed session needs at least this fraction of its bars to give a usable range
_MIN_SESSION_COVERAGE = 0.75
_COLUMNS = ("sess_id", "sess_open", "sess_high", "sess_low", "prev_range", "trend_ok", "sess_last")


@register
class VolatilityBreakout(Strategy):
    """Intraday volatility breakout on a 24h session that carries strong closes.

    Sessions
        A session is a 24h day starting at 00:00 UTC+``session_offset_hours`` (default
        9 -> 00:00 JST = 15:00 UTC). ``prepare`` adds per bar, causally:
        ``sess_id`` (session number), ``sess_open`` (open of the first bar of the
        current session, known at that bar), ``sess_high``/``sess_low`` (running
        high/low of the current session so far), ``prev_range`` (high-low of the
        previous COMPLETED session; NaN if that session is missing or < 75% covered),
        ``trend_ok`` (previous session close > SMA of the last ``trend_sessions``
        session closes, all from completed sessions) and ``sess_last`` (1 on the last
        bar of a session, derived from the timestamp only).

    Entry
        Flat, no entry yet this session, not the session's last bar, trend filter
        passes, and the bar closes above the trigger ``sess_open + k * prev_range``. At
        most ONE entry per session per symbol (also after a stop-out).

    Exit (session end, with momentum carry)
        On the last bar of every session the position is checked: if the session
        closes at/above ``sess_open + hold_k * prev_range`` (a strong close) it is
        carried into the next session, otherwise it is sold at the next session's first
        open. A carried position faces the same test at the end of each following
        session, so it rides a run of strong days and leaves after the first weak one.
        ``hold_k`` >= ~10 disables carrying (classic "always flat at session end").
        A position found in an unexpected session (data gap) is closed at once.

        Why: in crypto a range-expansion day that also closes strong tends to be
        followed by continuation over the next days (time-series momentum at 1-10 day
        horizons). Carrying those days both captures that drift and cuts the number of
        round trips, i.e. it raises the edge per trade relative to trading costs.

    Stop
        Protective stop at ``entry_close - stop_k * prev_range``; on each carry it is
        ratcheted up to ``session_close - stop_k * session_range`` (never lowered).
        stop_k = 0 disables stops (the session-end check still bounds the hold).

    Size
        Larry's volatility sizing: min(``max_weight``, target_risk / (prev_range /
        close)); target_risk = 0 means always ``max_weight``. ``max_weight`` defaults to
        1/len(symbols); with several symbols and ``max_weight`` > 1/n, simultaneous
        entries share whatever room is left (sum of weights <= 1, first come first
        served), so a breakout on one coin can use more of an otherwise idle sleeve.

    Expected behaviour
        Long only on range-expansion up days in an up-trend; mostly in cash. Most trades
        last < 1 day, strong ones a few days. Use timeframes that tile the session.
    """

    name = "vol_breakout"
    style = Style.AGGRESSIVE
    default_timeframe = "1h"
    default_symbols = ["btc_jpy"]
    default_params: dict[str, Any] = {
        "k": 0.8,  # breakout distance in units of the previous session range
        "session_offset_hours": 9,  # session starts at 00:00 local = UTC+offset
        "trend_sessions": 5,  # SMA length (sessions) for the trend filter; 0 disables
        "stop_k": 2.0,  # stop distance below entry in prev ranges; 0 disables
        "target_risk": 0.0,  # Larry sizing (0 = full cap): weight = target_risk / (range/price)
        "hold_k": -0.5,  # carry past session end if close >= open + hold_k*range (>=10: never)
        "max_weight": 0.0,  # per-symbol weight cap; 0 = 1/len(symbols)
    }
    description = "Volatility breakout on a JST trading day; carries strong closes, else flat at session end"

    @property
    def _bars_per_session(self) -> int:
        return max(1, _DAY // tf_seconds(self.timeframe))

    @property
    def warmup_bars(self) -> int:
        return int((max(1, int(self.params["trend_sessions"])) + 2) * self._bars_per_session)

    @property
    def _cap(self) -> float:
        mw = float(self.params["max_weight"])
        return min(1.0, mw) if mw > 0 else 1.0 / len(self.symbols)

    # ------------------------------------------------------------------ prepare
    def prepare(self, frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        p = self.params
        off = int(round(float(p["session_offset_hours"]) * 3600))
        tf = tf_seconds(self.timeframe)
        ntrend = int(p["trend_sessions"])
        min_bars = _MIN_SESSION_COVERAGE * self._bars_per_session
        out: dict[str, pd.DataFrame] = {}
        for sym, df in frames.items():
            df = df.copy()
            if df.empty:
                for c in _COLUMNS:
                    df[c] = pd.Series(dtype=float)
                out[sym] = df
                continue
            t = epoch_seconds(df.index)
            sess = (t + off) // _DAY
            df["sess_id"] = sess.astype(float)
            # last bar of a session: the next bar (t + tf) already belongs to a new session
            df["sess_last"] = (((t + tf + off) // _DAY) != sess).astype(float)

            # session open = open of the first bar with data in this session (causal: it
            # is forward-filled only within the session, never back-filled)
            sess_s = pd.Series(sess, index=df.index)
            has = df["open"].notna()
            first = has & (has.astype(int).groupby(sess_s).cumsum() == 1)
            df["sess_open"] = df["open"].where(first).groupby(sess_s).ffill()
            df["sess_high"] = df["high"].groupby(sess_s).cummax()
            df["sess_low"] = df["low"].groupby(sess_s).cummin()

            # completed-session aggregates, shifted by one session (calendar-continuous)
            g = df.groupby(sess_s)
            agg = pd.DataFrame(
                {
                    "high": g["high"].max(),
                    "low": g["low"].min(),
                    "close": g["close"].last(),
                    "n": g["close"].count(),
                }
            )
            agg = agg.reindex(np.arange(int(sess.min()), int(sess.max()) + 1))
            rng = (agg["high"] - agg["low"]).where(agg["n"] >= min_bars)
            if ntrend > 0:
                ma = agg["close"].rolling(ntrend, min_periods=ntrend).mean()
                trend = pd.Series(np.where(agg["close"] > ma, 1.0, 0.0), index=agg.index)
                trend = trend.where(ma.notna() & agg["close"].notna())
            else:
                trend = pd.Series(1.0, index=agg.index)
            prev_rng = rng.shift(1)
            prev_trend = trend.shift(1) if ntrend > 0 else trend
            df["prev_range"] = prev_rng.reindex(sess).to_numpy(dtype=float)
            df["trend_ok"] = prev_trend.reindex(sess).to_numpy(dtype=float)
            out[sym] = df
        return out

    # ------------------------------------------------------------------ on_bar
    def on_bar(self, ctx: BarContext) -> Signal:
        p = self.params
        k = float(p["k"])
        hold_k = float(p["hold_k"])
        stop_k = float(p["stop_k"])
        target_risk = float(p["target_risk"])
        cap = self._cap
        book: dict[str, dict[str, Any]] = ctx.state.setdefault("pos", {})
        changes: dict[str, float] = {}
        keep: list[str] = []
        stops: dict[str, float] = {}
        notes: list[str] = []

        for sym in self.symbols:
            rec = book.setdefault(sym, {})
            if sym in ctx.stopped:
                rec.pop("stop", None)
                notes.append(f"{sym}:stopped")
            close = ctx.price(sym)
            sid = ctx.value(sym, "sess_id")
            long = ctx.is_long(sym)
            if not (ok(close) and ok(sid)):
                if long:
                    keep.append(sym)
                    if "stop" in rec:
                        stops[sym] = rec["stop"]
                continue
            sess = int(sid)
            last = ctx.value(sym, "sess_last") > 0.5
            rng = ctx.value(sym, "prev_range")
            s_open = ctx.value(sym, "sess_open")

            if long:
                if rec.get("sess") != sess:
                    exit_now = True  # unexpected session (data gap / restored state)
                elif last:
                    strong = hold_k < 10 and ok(rng) and ok(s_open) and close >= s_open + hold_k * rng
                    exit_now = not strong
                    if strong:
                        rec["sess"] = sess + 1  # carry into the next session
                        if stop_k > 0:
                            s_rng = ctx.value(sym, "sess_high") - ctx.value(sym, "sess_low")
                            if ok(s_rng):
                                st = close - stop_k * s_rng
                                if st > 0:
                                    rec["stop"] = float(max(rec.get("stop", 0.0), st))
                        notes.append(f"{sym}:carry")
                else:
                    exit_now = False
                if exit_now:
                    changes[sym] = 0.0
                    rec.pop("stop", None)
                    notes.append(f"{sym}:session_end")
                else:
                    keep.append(sym)
                    if "stop" in rec:
                        stops[sym] = rec["stop"]
                continue

            rec.pop("stop", None)
            if last or rec.get("sess") == sess:
                continue  # never enter on the last bar; one entry per session
            trend = ctx.value(sym, "trend_ok")
            if not (ok(rng) and rng > 0 and ok(s_open) and ok(trend) and trend > 0.5):
                continue
            if close <= s_open + k * rng:
                continue
            w = cap
            if target_risk > 0:
                w = min(cap, target_risk / (rng / close))
            if w <= 0:
                continue
            changes[sym] = float(w)
            rec["sess"] = sess
            if stop_k > 0:
                st = close - stop_k * rng
                if st > 0:
                    rec["stop"] = float(st)
                    stops[sym] = float(st)
            notes.append(f"{sym}:breakout")

        note = ",".join(notes)
        if not changes:
            return Signal.hold(stops, note=note)
        return Signal(weights=compose_weights(ctx, self.symbols, changes, keep), stops=stops, note=note)
