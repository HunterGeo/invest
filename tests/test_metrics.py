"""Tests for backtest metrics on hand-computable series."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from coinbot.backtest.metrics import (
    compute_metrics,
    daily_returns,
    drawdown_series,
    exposure_from_fills,
    max_drawdown,
    max_drawdown_duration_days,
    monthly_returns,
    round_trips,
)
from coinbot.core.types import Fill, Side

T0 = pd.Timestamp("2024-01-01", tz="UTC")


def _daily(values, start=T0):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="D"), dtype=float)


def _fill(hours, side, amount, price, fee=0.0, sleeve="s", symbol="btc_jpy", reason="signal"):
    return Fill(T0 + pd.Timedelta(hours=hours), sleeve, symbol, side, amount, price, fee, reason)


def test_max_drawdown_known_series():
    eq = _daily([100, 120, 60, 90])
    assert max_drawdown(eq) == pytest.approx(0.5)
    np.testing.assert_allclose(drawdown_series(eq).to_numpy(), [0, 0, 0.5, 0.25])


def test_max_drawdown_duration():
    eq = _daily([100, 120, 60, 90, 130, 125, 126])
    # 120 (day 1) -> regained on day 4: 3 days; then 130 (day 4) never regained -> 2 days
    assert max_drawdown_duration_days(eq) == pytest.approx(3.0)
    assert max_drawdown_duration_days(_daily([100, 90, 80, 70, 60])) == pytest.approx(4.0)
    assert max_drawdown_duration_days(_daily([1, 2, 3])) == 0.0


def test_returns_cagr_and_calmar():
    eq = _daily(np.linspace(100, 200, 366))  # doubles in exactly 365 days
    m = compute_metrics(eq)
    assert m["total_return"] == pytest.approx(1.0)
    assert m["cagr"] == pytest.approx(1.0)
    assert m["max_drawdown"] == 0.0 and math.isnan(m["calmar"])
    assert m["days"] == pytest.approx(365)
    eq2 = _daily([100, 120, 60, 90])
    m2 = compute_metrics(eq2)
    years = 3 / 365
    assert m2["cagr"] == pytest.approx(0.9 ** (1 / years) - 1)
    assert m2["calmar"] == pytest.approx(m2["cagr"] / 0.5)


def test_daily_ratios_from_hourly_marks():
    # hourly marks (close-time convention): each day's last mark is midnight of the next day
    idx = pd.date_range(T0, periods=24 * 4 + 1, freq="h")
    day_close = {0: 100.0, 1: 110.0, 2: 99.0, 3: 108.9, 4: 108.9}
    vals = [day_close[(t - T0).days] if t.hour == 0 else 50.0 for t in idx]  # intraday noise
    eq = pd.Series(vals, index=idx)
    r = daily_returns(eq).to_numpy()
    np.testing.assert_allclose(r, [0.10, -0.10, 0.10, 0.0])
    m = compute_metrics(eq)
    mean, sd = np.mean(r), np.std(r, ddof=1)
    assert m["sharpe"] == pytest.approx(mean / sd * math.sqrt(365))
    downside = math.sqrt(np.mean(np.minimum(r, 0) ** 2))
    assert m["sortino"] == pytest.approx(mean / downside * math.sqrt(365))
    assert m["ann_vol"] == pytest.approx(sd * math.sqrt(365))
    assert m["max_drawdown"] == pytest.approx(1 - 50 / 110)  # 110 peak -> 50 intraday


def test_round_trips_flat_to_flat_with_partial_exits():
    fills = [
        _fill(0, Side.BUY, 1.0, 100.0, fee=1.0),
        _fill(10, Side.SELL, 0.5, 110.0, fee=0.5),
        _fill(20, Side.SELL, 0.5, 120.0, fee=0.5),
        _fill(30, Side.BUY, 2.0, 100.0),
        _fill(40, Side.SELL, 2.0, 90.0),
        _fill(50, Side.BUY, 1.0, 100.0),  # still open at the end -> not a trip
        _fill(5, Side.BUY, 1.0, 10.0, sleeve="other"),
        _fill(6, Side.SELL, 1.0, 11.0, sleeve="other"),
    ]
    rt = round_trips(fills)
    assert len(rt) == 3
    first = rt[(rt.sleeve == "s")].iloc[0]
    assert first["cost"] == pytest.approx(101.0)
    assert first["pnl"] == pytest.approx(54.5 + 59.5 - 101.0)
    assert first["return"] == pytest.approx((114.0 - 101.0) / 101.0)
    assert first["hold_hours"] == pytest.approx(20.0)
    assert first["n_fills"] == 3
    second = rt[(rt.sleeve == "s")].iloc[1]
    assert second["pnl"] == pytest.approx(-20.0)

    eq = pd.Series([1000.0, 1100.0], index=[T0, T0 + pd.Timedelta(hours=60)])
    m = compute_metrics(eq, fills)
    assert m["num_round_trips"] == 3
    assert m["win_rate"] == pytest.approx(2 / 3)
    assert m["profit_factor"] == pytest.approx((13.0 + 1.0) / 20.0)
    assert m["fees_paid"] == pytest.approx(2.0)
    assert m["avg_hold_hours"] == pytest.approx((20 + 10 + 1) / 3)
    notional = 100 + 55 + 60 + 200 + 180 + 100 + 10 + 11
    years = 60 / 24 / 365
    assert m["turnover"] == pytest.approx(notional / 1050.0 / years)


def test_exposure_time_weighted_union():
    fills = [
        _fill(0, Side.BUY, 1, 100, sleeve="a"),
        _fill(10, Side.SELL, 1, 100, sleeve="a"),
        _fill(5, Side.BUY, 1, 100, sleeve="b"),  # overlaps a -> union [0, 15)
        _fill(15, Side.SELL, 1, 100, sleeve="b"),
        _fill(30, Side.BUY, 1, 100, sleeve="a"),  # open until the end (40)
    ]
    assert exposure_from_fills(fills, T0, T0 + pd.Timedelta(hours=40)) == pytest.approx(25 / 40)
    assert exposure_from_fills([], T0, T0 + pd.Timedelta(hours=1)) == 0.0


def test_monthly_returns_table():
    idx = pd.DatetimeIndex(
        [T0, pd.Timestamp("2024-02-01", tz="UTC"), pd.Timestamp("2024-03-01", tz="UTC"), pd.Timestamp("2024-04-01", tz="UTC")]
    )
    eq = pd.Series([100.0, 110.0, 99.0, 99.0], index=idx)  # month-end marks (close-time convention)
    mr = monthly_returns(eq)
    assert list(mr.index) == [2024]
    assert mr.loc[2024, 1] == pytest.approx(0.10)
    assert mr.loc[2024, 2] == pytest.approx(-0.10)
    assert mr.loc[2024, 3] == pytest.approx(0.0)
    assert math.isnan(mr.loc[2024, 4])
    assert mr.loc[2024, "Year"] == pytest.approx(-0.01)


def test_degenerate_inputs():
    m = compute_metrics(pd.Series([100.0], index=[T0]))
    assert math.isnan(m["cagr"]) and m["num_round_trips"] == 0
    flat = compute_metrics(_daily([100.0] * 10))
    assert flat["total_return"] == 0 and flat["max_drawdown"] == 0 and math.isnan(flat["sharpe"])
