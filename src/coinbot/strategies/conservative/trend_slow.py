"""Slow multi-speed Donchian trend ensemble on daily bars (BTC + ETH)."""

from __future__ import annotations

from typing import Any, ClassVar

from coinbot.strategies.base import register
from coinbot.strategies.conservative._trend import DonchianTrendEnsemble


@register
class TrendSlow(DonchianTrendEnsemble):
    """Cycle-horizon trend following: four Donchian trend states on daily bars.

    With the default ``base_n = 15`` the speeds are 15/30/60/120 days (exits on
    8/15/30/60-day closing lows). Same mechanics as ``trend_fast`` (mean of the four
    states x volatility-target scalar, 0.25 size steps, ATR chandelier crash stop,
    cool-down / re-arm after a stop; see
    :class:`~coinbot.strategies.conservative._trend.DonchianTrendEnsemble`).

    Role in the conservative bucket: the "core" holding that stays invested through
    the multi-month legs of a crypto bull market, where the 4h sleeve keeps getting
    shaken out by 10-20% pullbacks and has to re-buy higher. It is slower to exit a
    top, so it carries most of the bucket's trend drawdown; vol targeting on a
    30-day estimate de-risks it as volatility expands. Trades only a handful
    of times a year, so costs are negligible.
    """

    name: ClassVar[str] = "trend_slow"
    default_timeframe: ClassVar[str] = "1d"
    description: ClassVar[str] = "4-speed Donchian trend ensemble (15-120d) + vol target + crash stop"
    default_params: ClassVar[dict[str, Any]] = {
        "base_n": 15,  # fastest Donchian lookback (bars); speeds = base_n * (1, 2, 4, 8)
        "target_vol": 0.4,  # annualised vol target per symbol share
        "vol_lookback": 30,  # bars for realised vol (days)
        "atr_mult": 6.0,  # chandelier crash stop in ATR(20); 0 disables
        "max_weight": 1.0,  # max fraction of the symbol's 1/N share
        "cooldown": 3,  # bars to wait after a stop before re-entering
    }
