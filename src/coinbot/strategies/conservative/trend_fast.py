"""Fast multi-speed Donchian trend ensemble on 4h bars (BTC + ETH)."""

from __future__ import annotations

from typing import Any, ClassVar

from coinbot.strategies.base import register
from coinbot.strategies.conservative._trend import DonchianTrendEnsemble


@register
class TrendFast(DonchianTrendEnsemble):
    """Swing-horizon trend following: four Donchian trend states on 4h bars.

    With the default ``base_n = 30`` the four speeds are 30/60/120/240 bars, i.e.
    5/10/20/40 days, each exiting on a channel half as long. The position is the mean
    of the four states times a volatility-target scalar (see
    :class:`~coinbot.strategies.conservative._trend.DonchianTrendEnsemble` for the
    full rules: 0.25 size steps, ATR chandelier crash stop, cool-down and re-arm after
    a stop).

    Why 4h: evaluating six times a day lets the ensemble cut exposure within hours of a
    breakdown instead of waiting for a daily close, which in crypto (24/7, frequent
    multi-hour liquidation cascades) is where most of a daily trend system's drawdown
    comes from. Horizons of 5-40 days still sit well above the intraday noise, so the
    sleeve trades ~35 round trips a year across two coins and is cost-robust. Exposure
    is sized on a 30-day realised-vol estimate (a 4h-bar estimate over a shorter window
    is dominated by intraday noise).
    Default symbols BTC and ETH (each its own 1/2 sub-book) diversify the trend timing.
    """

    name: ClassVar[str] = "trend_fast"
    default_timeframe: ClassVar[str] = "4h"
    description: ClassVar[str] = "4-speed Donchian trend ensemble (5-40d) + vol target + crash stop"
    default_params: ClassVar[dict[str, Any]] = {
        "base_n": 30,  # fastest Donchian lookback (bars); speeds = base_n * (1, 2, 4, 8)
        "target_vol": 0.4,  # annualised vol target per symbol share
        "vol_lookback": 180,  # bars for realised vol (180 x 4h = 30 days)
        "atr_mult": 6.0,  # chandelier crash stop in ATR(20); 0 disables
        "max_weight": 1.0,  # max fraction of the symbol's 1/N share
        "cooldown": 3,  # bars to wait after a stop before re-entering
    }
