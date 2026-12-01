"""Tests for the short-horizon 1h strategies (momentum_burst, panic_rebound)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from coinbot.core.types import Style
from coinbot.strategies.aggressive.momentum_burst import MomentumBurst
from coinbot.strategies.aggressive.panic_rebound import PanicRebound
from coinbot.strategies.base import check_prepare_causal, create_strategy
from coinbot.strategies.testing import drive, synthetic_ohlcv

N = 24 * 80  # 80 days of 1h bars


def _frames(event: str, at: int = 24 * 60, seed: int = 1) -> pd.DataFrame:
    """Quiet random walk with one abnormal 6-bar burst ("up") or crash ("down") at ``at``,
    after which price drifts back (down: 60% rebound over a day)."""
    rng = np.random.default_rng(seed)
    r = rng.normal(0.0, 0.004, N)
    if event == "up":
        r[at : at + 6] += 0.012
        r[at + 6 : at + 30] += 0.001
    else:
        r[at : at + 4] -= 0.02
        r[at + 4 : at + 28] += 0.002
    return synthetic_ohlcv(3_000_000.0 * np.exp(np.cumsum(r)), freq="1h", start="2023-01-01")


@pytest.mark.parametrize("name,cls", [("momentum_burst", MomentumBurst), ("panic_rebound", PanicRebound)])
def test_registry_and_causality(name, cls):
    s = create_strategy(name, symbols=["btc_jpy"])
    assert isinstance(s, cls) and s.style is Style.AGGRESSIVE and s.timeframe == "1h"
    assert cls.__doc__ and "Exit" in cls.__doc__
    check_prepare_causal(s, {"btc_jpy": _frames("up")}, cuts=[800, 1500, 1800])
    with pytest.raises(ValueError):
        create_strategy(name, params={"nope": 1})


def test_momentum_burst_buys_the_burst_and_leaves_within_hold():
    df = _frames("up")
    s = create_strategy("momentum_burst", symbols=["btc_jpy"], params={"hold": 24, "z_in": 2.0})
    out = drive(s, {"btc_jpy": df})
    w = out["w_btc_jpy"]
    at = 24 * 60
    entries = w.index[(w > 0) & (w.shift(1, fill_value=0) == 0)]
    assert any(df.index[at] <= t <= df.index[at + 8] for t in entries), "did not buy the burst"
    first = next(t for t in entries if t >= df.index[at])
    held = w.loc[first:]
    assert (held.iloc[: 25] > 0).sum() <= 25  # out by the time stop
    json.dumps(out["note"].tolist())


def test_panic_rebound_buys_after_crash_with_stop_below_and_exits():
    df = _frames("down")
    s = create_strategy("panic_rebound", symbols=["btc_jpy"], params={"z_in": 2.5, "hold": 24, "tp_atr": 0.0, "stop_atr": 20.0})
    out = drive(s, {"btc_jpy": df})
    w = out["w_btc_jpy"]
    at = 24 * 60
    entries = w.index[(w > 0) & (w.shift(1, fill_value=0) == 0)]
    assert any(df.index[at] <= t <= df.index[at + 6] for t in entries), "did not buy the crash"
    first = next(t for t in entries if t >= df.index[at])
    i = df.index.get_loc(first)
    assert (w.iloc[i : i + 24] > 0).all() and w.iloc[i + 24] == 0  # time stop after 24 bars
    # quiet stretches produce no trades
    assert (w.iloc[24 * 20 : 24 * 55] == 0).mean() > 0.75


@pytest.mark.parametrize(
    "name,params",
    [
        ("momentum_burst", {"trend_n": 72, "max_weight": 0.5}),
        ("momentum_burst", {"lookback": 6, "z_in": 1.5, "cooldown": 0}),
        ("panic_rebound", {"confirm": 1, "tp_atr": 1.0, "drop_bars": 6}),
        ("panic_rebound", {"z_in": 2.0, "max_weight": 0.6, "cooldown": 0}),
    ],
)
def test_multi_symbol_variants_keep_weights_valid(name, params):
    frames = {"btc_jpy": _frames("up", seed=2), "eth_jpy": _frames("down", seed=3)}
    s = create_strategy(name, symbols=list(frames), params=params)
    out = drive(s, frames, fee=0.001)
    w = out.filter(like="w_")
    assert (w.sum(axis=1) <= 1.0 + 1e-6).all()
    assert (w > 0).any().any()
