"""Sleeve order sizing around exchange minimums."""

from __future__ import annotations

import pytest

from coinbot.core.types import Side, Style
from coinbot.portfolio.sleeve import Sleeve

PX = {"btc_jpy": 10_000_000.0}
MIN = {"btc_jpy": 0.001}


def _sleeve(qty: float) -> Sleeve:
    s = Sleeve("s", Style.CONSERVATIVE, 100_000.0, ["btc_jpy"])
    s.apply_fill("btc_jpy", Side.BUY, qty, PX["btc_jpy"], 0.0)
    return s


def test_trim_that_would_leave_unsellable_dust_becomes_full_exit():
    s = _sleeve(0.0016)  # ¥16,000 of a ¥100,000 sleeve
    # target ¥4,000 -> sell 0.0012 would leave 0.0004 BTC, below the 0.001 minimum
    d = s.target_deltas({"btc_jpy": 0.04}, PX, 0.0, 0.0, MIN)
    assert d == {"btc_jpy": pytest.approx(-0.0016)}


def test_trim_leaving_a_sellable_remainder_is_kept():
    s = _sleeve(0.004)
    d = s.target_deltas({"btc_jpy": 0.2}, PX, 0.0, 0.0, MIN)  # -> 0.002 BTC
    assert d == {"btc_jpy": pytest.approx(-0.002)}


def test_trim_below_minimum_is_skipped():
    s = _sleeve(0.004)
    assert s.target_deltas({"btc_jpy": 0.35}, PX, 0.0, 0.0, MIN) == {}  # -0.0005 < minimum
