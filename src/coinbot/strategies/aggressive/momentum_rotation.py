"""Dual (cross-sectional + absolute) momentum rotation across coins (aggressive)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from coinbot.core.timeframes import tf_seconds
from coinbot.core.types import Style
from coinbot.strategies import indicators as ind
from coinbot.strategies.aggressive._common import compose_weights, ok
from coinbot.strategies.base import BarContext, Signal, Strategy, register

_ATR_N = 14  # ATR period of the catastrophe trailing stop


@register
class MomentumRotation(Strategy):
    """Rotate into the strongest coins while they are in an absolute up-trend.

    Score
        Blend (mean) of simple returns over ``lookback``//4, ``lookback``//2 and
        ``lookback`` bars (3/7/14 days by default). With ``vol_adjust`` the blend is divided
        by the realised volatility over the ``lookback`` horizon (std of log returns *
        sqrt(lookback)), i.e. a dimensionless momentum z-score; otherwise the raw return
        blend is used, which favours the fastest (usually most volatile) movers.
        ``switch_margin`` is in the same units as the score (re-tune it, e.g. ~0.3,
        when switching ``vol_adjust`` on).

    Eligibility (absolute momentum)
        Hold only while score > 0 AND close > SMA(``trend_n``). A NEW entry also needs
        score > ``switch_margin`` (an empty slot counts as cash with score 0 that must
        be beaten by the margin - entry/exit hysteresis). NaN rows (coin not listed yet
        / missing) are skipped; a held coin with unknown data is kept (stop still on).

    Market regime
        With ``regime_n`` > 0 the FIRST symbol (``btc_jpy`` by convention, the market
        factor) must also close above its SMA(``regime_n``): when it does not, nothing
        new is bought and every holding is sold (the sleeve goes to cash). Why: coin
        returns are dominated by one common factor and their correlations jump towards
        1 in sell-offs, so in a BTC bear regime the cross-section offers no shelter -
        the strongest alt still tends to fall, usually harder than BTC (beta > 1).

    Rebalance
        Every ``rebalance_bars`` bars (schedule kept in ``ctx.state`` from bar timestamps)
        select the ``top_k`` best eligible coins at 1/top_k each, cash for unfilled
        slots. Between rebalances a held coin that fails the absolute filter is sold
        immediately, but its slot stays in cash until the next scheduled rebalance
        (refilling at once mostly buys whipsaw). An incumbent is only replaced when a
        challenger's score beats it by more than ``switch_margin`` (no turnover from
        tiny rank flips). If the holdings do not change the strategy
        returns Signal.hold (no drift rebalancing); when they do change, every selected
        coin is reset to 1/top_k (pure exits leave the others untouched).

    Stop
        Per holding chandelier stop: highest high since entry - ``atr_mult`` *
        ATR(14), ratchet-only (a wide catastrophe stop; normal exits come from the
        momentum / trend / regime filters). A coin that got stopped out is not re-bought until
        the next scheduled rebalance.

    Expected behaviour
        Fully invested in the 1-2 leading coins during alt/crypto bull phases, rotates
        when leadership changes, and is in cash in broad bear markets (BTC below its
        100-day SMA). Decisions every 3 days, ~20 round trips a year, big upside
        capture, large but trend-limited drawdowns.
    """

    name = "momentum_rotation"
    style = Style.AGGRESSIVE
    default_timeframe = "1d"
    default_symbols = ["btc_jpy", "eth_jpy", "xrp_jpy", "sol_jpy"]
    default_params: dict[str, Any] = {
        "lookback": 14,  # longest momentum lookback (also uses //2 and //4)
        "vol_adjust": False,  # divide score by realised vol over the lookback
        "trend_n": 50,  # absolute filter: close > SMA(trend_n)
        "top_k": 2,  # number of coins held (each 1/top_k)
        "rebalance_bars": 3,  # scheduled rebalance period (bars)
        "switch_margin": 0.05,  # challenger must beat incumbent (or cash=0) by this
        "atr_mult": 6.0,  # trailing stop distance in ATR(14)s
        "regime_n": 100,  # market filter: first symbol close > SMA(regime_n); 0 disables
    }
    description = "Dual momentum rotation into the top-k coins with SMA filter and ATR trailing stops"

    @property
    def _lookbacks(self) -> list[int]:
        lb = int(self.params["lookback"])
        return sorted({max(1, lb // 4), max(1, lb // 2), max(1, lb)})

    @property
    def warmup_bars(self) -> int:
        p = self.params
        return int(max(p["lookback"], p["trend_n"], p["regime_n"], 2 * _ATR_N) + 1)

    # ------------------------------------------------------------------ prepare
    def prepare(self, frames: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
        p = self.params
        lb = int(p["lookback"])
        out: dict[str, pd.DataFrame] = {}
        for sym, df in frames.items():
            df = df.copy()
            close = df["close"]
            score = sum(ind.roc(close, n) for n in self._lookbacks) / len(self._lookbacks)
            if p["vol_adjust"]:
                vol = ind.log_returns(close).rolling(lb, min_periods=lb).std(ddof=0) * np.sqrt(lb)
                score = score / vol.where(vol > 0)
            df["score"] = score
            df["sma"] = ind.sma(close, int(p["trend_n"]))
            df["atr"] = ind.atr(df, _ATR_N)
            out[sym] = df
        # market regime from the first symbol, copied to every frame (frames are aligned)
        rn = int(p["regime_n"])
        if out:
            mkt = out[self.symbols[0]]["close"] if self.symbols[0] in out else next(iter(out.values()))["close"]
            if rn > 0:
                ma = ind.sma(mkt, rn)
                regime = (mkt > ma).astype(float).where(ma.notna() & mkt.notna())
            else:
                regime = pd.Series(1.0, index=mkt.index)
            for sym in out:
                out[sym]["mkt_ok"] = regime.reindex(out[sym].index).to_numpy(dtype=float)
        return out

    # ------------------------------------------------------------------ helpers
    def _eligible(self, ctx: BarContext, sym: str) -> bool:
        close = ctx.price(sym)
        score = ctx.value(sym, "score")
        sma = ctx.value(sym, "sma")
        atr = ctx.value(sym, "atr")
        mkt = ctx.value(sym, "mkt_ok")
        return ok(close) and ok(score) and ok(sma) and ok(atr) and score > 0 and close > sma and ok(mkt) and mkt > 0.5

    def _fails(self, ctx: BarContext, sym: str) -> bool:
        """A held coin definitely fails the absolute filter (unknown data never fails)."""
        close = ctx.price(sym)
        score = ctx.value(sym, "score")
        sma = ctx.value(sym, "sma")
        if not ok(close):
            return False
        mkt = ctx.value(sym, "mkt_ok")
        return (ok(score) and score <= 0) or (ok(sma) and close <= sma) or (ok(mkt) and mkt < 0.5)

    def _select(self, ctx: BarContext, held: list[str]) -> list[str]:
        p = self.params
        top_k = max(1, int(p["top_k"]))
        margin = float(p["switch_margin"])
        score = {s: ctx.value(s, "score") for s in self.symbols}
        # held coins that cannot be traded right now stay where they are
        frozen = [s for s in held if not ok(ctx.price(s))]
        incumbents = [s for s in held if s not in frozen and not self._fails(ctx, s)]
        incumbents.sort(key=lambda s: score[s] if ok(score[s]) else -np.inf, reverse=True)
        slots = max(0, top_k - len(frozen))
        selected = incumbents[:slots]
        challengers = [
            s
            for s in self.symbols
            if s not in held and s not in ctx.stopped and self._eligible(ctx, s)
        ]
        challengers.sort(key=lambda s: score[s], reverse=True)
        for c in challengers:
            if len(selected) < slots:
                # an empty slot is "cash" with score 0: beat it by the margin as well
                if score[c] > margin:
                    selected.append(c)
                continue
            if not selected:
                break
            weakest = min(selected, key=lambda s: score[s] if ok(score[s]) else -np.inf)
            ws = score[weakest]
            if not ok(ws) or score[c] > ws + margin:
                selected[selected.index(weakest)] = c
            else:
                break  # challengers are sorted: nobody further down can win either
        return frozen + selected

    # ------------------------------------------------------------------ on_bar
    def on_bar(self, ctx: BarContext) -> Signal:
        p = self.params
        top_k = max(1, int(p["top_k"]))
        mult = float(p["atr_mult"])
        state = ctx.state
        book: dict[str, dict[str, float]] = state.setdefault("pos", {})
        notes: list[str] = [f"{s}:stopped" for s in sorted(ctx.stopped)]

        held = [s for s in self.symbols if ctx.is_long(s)]
        for s in list(book):
            if s not in held:
                book.pop(s)

        bar_num = int(ctx.time.timestamp()) // tf_seconds(self.timeframe)
        last = state.get("last_rebal")
        scheduled = last is None or bar_num - int(last) >= int(p["rebalance_bars"])
        if scheduled:
            state["last_rebal"] = int(bar_num)
            target = self._select(ctx, held)
        else:
            # off-schedule: only drop holdings that failed the absolute filter; their
            # slots (and those of stopped-out coins) stay in cash until the next
            # scheduled rebalance - buying the next marginal candidate at once mostly
            # buys whipsaw
            target = [s for s in held if not self._fails(ctx, s)]

        # trailing stops for everything we will hold after this bar
        stops: dict[str, float] = {}
        new = [s for s in target if s not in held]
        for s in target:
            high = ctx.value(s, "high")
            close = ctx.price(s)
            atr = ctx.value(s, "atr")
            rec = book.get(s)
            if rec is None:
                base = high if ok(high) else close
                if not ok(base):
                    continue
                rec = {"hh": float(max(base, close)) if ok(close) else float(base), "stop": 0.0}
            elif ok(high):
                rec["hh"] = float(max(rec["hh"], high))
            if ok(atr):
                rec["stop"] = float(max(rec["stop"], rec["hh"] - mult * atr))
            book[s] = rec
            if rec["stop"] > 0:
                stops[s] = rec["stop"]

        if set(target) == set(held):
            return Signal.hold(stops, note=",".join(notes))

        exits = [s for s in held if s not in target]
        for s in exits:
            book.pop(s, None)
        notes += [f"{s}:exit" for s in exits] + [f"{s}:enter" for s in new]
        changes: dict[str, float] = {s: 0.0 for s in exits}
        if new:
            for s in target:
                if ok(ctx.price(s)):
                    changes[s] = 1.0 / top_k
        keep = [s for s in target if s not in changes]
        weights = compose_weights(ctx, self.symbols, changes, keep)
        return Signal(weights=weights, stops=stops, note=",".join(notes))
