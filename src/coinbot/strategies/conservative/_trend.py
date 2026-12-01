"""Multi-speed Donchian trend ensemble shared by ``trend_fast`` and ``trend_slow``.

Not a strategy module: the concrete, registered strategies subclass
:class:`DonchianTrendEnsemble` and only change the default timeframe and parameters.
"""

from __future__ import annotations

from typing import Any, ClassVar

import pandas as pd

from coinbot.core.timeframes import bars_per_year
from coinbot.core.types import Style
from coinbot.strategies import indicators as ind
from coinbot.strategies.base import BarContext, Signal, Strategy
from coinbot.strategies.conservative._common import (
    donchian_state,
    emit,
    finite,
    quantize_level,
    symbol_cap,
)


class DonchianTrendEnsemble(Strategy):
    """Average of four turtle-style trend states at doubling speeds, vol-targeted.

    Each symbol is traded independently on its own 1/N share of the sleeve:

    - Signals: for ``n`` in ``base_n * (1, 2, 4, 8)`` a Donchian *state* that switches
      on when the close makes a new ``n``-bar closing high and off when it makes a new
      ``n/2``-bar closing low (hysteresis: in between it keeps its last value).
      ``frac`` = mean of the four states, so the exposure builds up in quarters as
      faster and then slower trends confirm, and unwinds a quarter at a time.
    - Size: ``frac * target_vol / realised_vol(vol_lookback)`` of the symbol's share,
      capped at ``max_weight`` and snapped to steps of 0.25 with hysteresis
      (:func:`quantize_level`). Calm trends get more size, violent ones less.
    - Crash stop (``atr_mult > 0``): chandelier ``highest high since entry - atr_mult *
      ATR(20)``, ratcheting up only, re-emitted every bar so the engine can sell
      intrabar. A close at/below it also exits. After a stop the symbol waits
      ``cooldown`` bars and re-enters only once the ensemble was fully off or the close
      makes a fresh ``base_n``-bar high (no buying back the same breakdown).

    Rationale: crypto trends are persistent but their horizon varies a lot between
    cycles, so no single lookback is reliable. Averaging four horizons removes most of
    the lookback-choice risk, and partial exits mean a false signal costs only a
    quarter of the position. Breakout entries / channel-low exits have built-in
    hysteresis (fewer whipsaws than a price-vs-MA rule). Volatility targeting cuts
    exposure when realised vol jumps, which in crypto tends to precede or accompany the
    big drawdowns. Long-only and flat in downtrends.
    """

    style: ClassVar[Style] = Style.CONSERVATIVE
    default_symbols: ClassVar[list[str]] = ["btc_jpy", "eth_jpy"]

    SPEEDS: ClassVar[tuple[int, ...]] = (1, 2, 4, 8)  # multiples of base_n
    EXIT_FRACTION: ClassVar[float] = 0.5  # exit channel = n * EXIT_FRACTION bars
    ATR_N: ClassVar[int] = 20
    WEIGHT_STEP: ClassVar[float] = 0.25

    def speeds(self) -> list[int]:
        b = int(self.params["base_n"])
        return [max(2, b * m) for m in self.SPEEDS]

    @property
    def warmup_bars(self) -> int:
        longest = max(self.speeds())
        return max(longest + 1, int(self.params["vol_lookback"]) + 1, 3 * self.ATR_N)

    def prepare(self, frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        p = self.params
        ppy = bars_per_year(self.timeframe)
        base = int(p["base_n"])
        out = {}
        for sym, df in frames.items():
            df = df.copy()
            c = df["close"]
            states = []
            for k, n in enumerate(self.speeds()):
                st = donchian_state(c, n, max(2, int(round(n * self.EXIT_FRACTION))))
                df[f"te_s{k}"] = st
                states.append(st)
            df["te_frac"] = pd.concat(states, axis=1).mean(axis=1, skipna=False)
            df["te_vol"] = ind.realized_vol(c, int(p["vol_lookback"]), ppy)
            df["te_atr"] = ind.atr(df, self.ATR_N)
            df["te_hh"] = c.rolling(base, min_periods=base).max().shift(1)
            out[sym] = df
        return out

    @staticmethod
    def _flat_state() -> dict[str, Any]:
        return {"lvl": 0.0, "hwm": None, "stop": None, "cool": 0, "armed": True}

    def _stop_out(self, st: dict[str, Any]) -> None:
        st.update(self._flat_state())
        st.update(cool=int(self.params["cooldown"]), armed=False)

    def on_bar(self, ctx: BarContext) -> Signal:
        p = self.params
        cap = symbol_cap(self.symbols)
        k = float(p["atr_mult"])
        max_w = float(p["max_weight"])
        book: dict[str, dict[str, Any]] = ctx.state.setdefault("sym", {})
        targets: dict[str, float] = {}
        stops: dict[str, float] = {}
        notes: list[str] = []

        for s in self.symbols:
            st = book.setdefault(s, self._flat_state())
            if s in ctx.stopped:  # the engine sold us out at the stop
                self._stop_out(st)
                notes.append(f"{s}:stopped")

            c = ctx.price(s)
            hi = ctx.value(s, "high")
            frac = ctx.value(s, "te_frac")
            vol = ctx.value(s, "te_vol")
            a = ctx.value(s, "te_atr")

            if not finite(c, hi, frac, vol, a) or vol <= 0.0:
                # warm-up / not listed yet / data gap: never open; keep an existing position
                if st["lvl"] > 0.0:
                    targets[s] = st["lvl"] * cap
                    if st["stop"] is not None:
                        stops[s] = float(st["stop"])
                else:
                    st.update(self._flat_state())
                    targets[s] = 0.0
                continue

            raw = frac * float(p["target_vol"]) / vol
            if not st["armed"]:
                hh = ctx.value(s, "te_hh")
                if frac <= 0.0 or (st["cool"] == 0 and finite(hh) and c > hh):
                    st["armed"] = True
            if st["cool"] > 0:  # the stop bar counts as the first cool-down bar
                st["cool"] -= 1

            if st["lvl"] > 0.0:
                hwm = max(float(st["hwm"]), hi)
                st["hwm"] = hwm
                if k > 0.0:
                    st["stop"] = max(float(st["stop"]), hwm - k * a)
                if k > 0.0 and c <= float(st["stop"]):
                    self._stop_out(st)
                    notes.append(f"{s}:stop_close")
                else:
                    lvl = quantize_level(raw, st["lvl"], self.WEIGHT_STEP, max_w)
                    if lvl <= 0.0:
                        st.update(self._flat_state())
                        notes.append(f"{s}:exit")
                    else:
                        if lvl != st["lvl"]:
                            notes.append(f"{s}:size={lvl:g}")
                        st["lvl"] = lvl
            elif st["armed"] and st["cool"] == 0:
                lvl = quantize_level(raw, 0.0, self.WEIGHT_STEP, max_w)
                stop = c - k * a if k > 0.0 else None
                if lvl > 0.0 and (stop is None or stop > 0.0):
                    st.update(lvl=lvl, hwm=c, stop=stop)
                    notes.append(f"{s}:entry={lvl:g}")

            targets[s] = st["lvl"] * cap
            if st["lvl"] > 0.0 and st["stop"] is not None:
                stops[s] = float(st["stop"])

        return emit(ctx, self.symbols, targets, stops, " ".join(notes))
