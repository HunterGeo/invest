"""Dashboard data + HTTP routes against a real (paper) state written by the Runner."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from datetime import datetime, timezone

import pandas as pd
import pytest

from coinbot.backtest.synthetic import synthetic_universe
from coinbot.config import BotConfig, StrategySpec
from coinbot.core.types import Fill, Side, Style, Ticker
from coinbot.dashboard.data import DashboardData
from coinbot.dashboard.server import serve
from coinbot.exchange.base import Exchange, MarketRules
from coinbot.exchange.paper import PaperExchange
from coinbot.live.runner import Runner
from coinbot.live.state import StateStore

FRAMES = synthetic_universe(["btc_jpy", "eth_jpy"], start="2025-01-01", periods=24 * 500, seed=3)
NOW = FRAMES["btc_jpy"].index[-1] + pd.Timedelta(hours=1, minutes=5)


class Public(Exchange):
    name = "public-fake"

    def market_rules(self, symbol):
        return MarketRules(symbol, 0.001 if symbol == "btc_jpy" else 0.01, 1e-8, 1.0, 500.0, 0.0, 0.0)

    def get_ticker(self, symbol):
        p = float(FRAMES[symbol]["close"].iloc[-1])
        return Ticker(symbol, p, p * 0.999, p * 1.001, datetime.now(timezone.utc))

    def get_balances(self):  # pragma: no cover
        return {}

    def place_order(self, req):  # pragma: no cover
        raise AssertionError

    def cancel_order(self, order_id, symbol):  # pragma: no cover
        raise AssertionError

    def get_order(self, order_id, symbol):  # pragma: no cover
        raise AssertionError

    def open_orders(self, symbol=None):  # pragma: no cover
        return []


class Feed:
    def refresh(self, pair, now=None):
        return FRAMES[pair]


@pytest.fixture
def data(tmp_path):
    cfg = BotConfig(
        capital_jpy=0.0,
        capital_assets={"btc": 0.03},
        state_dir=str(tmp_path / "state"),
        strategies=[
            StrategySpec("c_trend", "trend_fast", Style.CONSERVATIVE, 1.0, ["btc_jpy", "eth_jpy"], "4h"),
            StrategySpec("a_break", "donchian_breakout", Style.AGGRESSIVE, 1.0, ["btc_jpy"], "4h"),
        ],
    )
    cfg.validate()
    store = StateStore(cfg.state_dir, "paper")
    ex = PaperExchange(balances={"btc": 0.03}, source=Public(), use_order_book=False)
    r = Runner(cfg, ex, feed=Feed(), store=store)
    r.setup()
    r.last_signals["a_break"] = {"bar": NOW.isoformat(), "time": NOW.isoformat(), "weights": {"btc_jpy": 0.0}, "stops": {}, "note": "x"}
    r.save()
    px = float(FRAMES["btc_jpy"]["close"].iloc[-1])
    store.append_fills([Fill(NOW.to_pydatetime(), "a_break", "btc_jpy", Side.SELL, 0.015, px, 0.0, "signal")])
    for k in range(3):
        t = (NOW + pd.Timedelta(minutes=5 * k)).to_pydatetime()
        store.append_equity(t, 0.03 * px, {"a_break": 0.015 * px, "c_trend": 0.015 * px})
    return DashboardData(cfg, "paper", Public(), Feed(), clock=lambda: NOW)


def test_overview_reads_state_and_is_json_safe(data):
    ov = data.overview()
    json.dumps(ov, allow_nan=False)
    assert ov["has_state"] is True
    assert {r["id"] for r in ov["sleeves"]} == {"c_trend", "a_break"}
    a = next(r for r in ov["sleeves"] if r["id"] == "a_break")
    assert a["positions"]["btc_jpy"]["qty"] == pytest.approx(0.015)
    assert a["signal"]["note"] == "x"
    assert ov["total"]["holdings"]["btc_jpy"] == pytest.approx(0.03)
    assert [m["symbol"] for m in ov["market"]] == ["btc_jpy", "eth_jpy"]
    assert ov["market"][0]["vs_ma100d"] is not None
    assert ov["fills"][0]["sleeve"] == "a_break"


def test_equity_journal(data):
    eq = data.equity()
    assert eq["columns"] == ["total", "a_break", "c_trend"]
    assert len(eq["rows"]) == 3


def test_sleeve_chart_has_candles_overlays_and_replay(data):
    d = data.sleeve("a_break", days=60)
    json.dumps(d, allow_nan=False)
    assert d["timeframe"] == "4h" and len(d["candles"]) == pytest.approx(60 * 6, abs=7)
    names = {o["name"] for o in d["overlays"]}
    assert {"dc_upper", "dc_lower"} <= names  # price-scale indicators become overlays
    assert "atr" not in names and "atr" in d["indicator_values"]
    assert d["replay"]["equity"] and d["replay"]["capital"] > 0
    assert d["paper"]["fills"][0]["side"] == "sell"
    other = data.sleeve("c_trend", symbol="eth_jpy", days=30)
    assert other["symbol"] == "eth_jpy"
    with pytest.raises(KeyError):
        data.sleeve("nope")
    with pytest.raises(KeyError):
        data.sleeve("a_break", symbol="eth_jpy")


def test_http_routes(data):
    httpd = serve(data, "127.0.0.1", 0)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        page = urllib.request.urlopen(base + "/").read().decode()
        assert "coinbot 看板" in page
        ov = json.load(urllib.request.urlopen(base + "/api/overview"))
        assert ov["mode"] == "paper"
        d = json.load(urllib.request.urlopen(base + "/api/sleeve?id=a_break&days=30"))
        assert d["id"] == "a_break"
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/api/sleeve?id=nope")
        assert e.value.code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()
