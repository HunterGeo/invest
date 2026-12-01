"""PaperExchange tests with a fake price source (no network)."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from coinbot.config import ExecutionConfig, RiskConfig
from coinbot.core.types import OrderRequest, Side, Style, Ticker
from coinbot.exchange.base import Exchange, ExchangeError, MarketRules
from coinbot.exchange.common import OrderBook
from coinbot.exchange.paper import PaperExchange

NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)
RULES = MarketRules("btc_jpy", 0.001, 1e-8, 1.0, 500.0, maker_fee=0.0005, taker_fee=0.001)


class FakeSource(Exchange):
    name = "fake"

    def __init__(self, bid=9_990_000.0, ask=10_000_000.0, last=None, asks=None, bids=None):
        self.bid, self.ask, self.last = bid, ask, last
        self.asks = asks if asks is not None else [(10_000_000.0, 0.01), (10_010_000.0, 0.02), (10_050_000.0, 1.0)]
        self.bids = bids if bids is not None else [(9_990_000.0, 0.01), (9_980_000.0, 0.02), (9_900_000.0, 1.0)]
        self.book_fails = False

    def market_rules(self, symbol):
        return RULES

    def get_ticker(self, symbol):
        last = self.last if self.last is not None else (self.bid + self.ask) / 2
        return Ticker(symbol, last, self.bid, self.ask, NOW)

    def get_order_book(self, symbol):
        if self.book_fails:
            raise ExchangeError("book down", retryable=True)
        return OrderBook(symbol, list(self.asks), list(self.bids), NOW)

    def get_balances(self):  # pragma: no cover - unused
        raise NotImplementedError

    def place_order(self, req):  # pragma: no cover
        raise NotImplementedError

    def cancel_order(self, order_id, symbol):  # pragma: no cover
        raise NotImplementedError

    def get_order(self, order_id, symbol):  # pragma: no cover
        raise NotImplementedError

    def open_orders(self, symbol=None):  # pragma: no cover
        raise NotImplementedError


def paper(jpy=1_000_000.0, **kw):
    src = FakeSource(**kw)
    return PaperExchange({"jpy": jpy}, src, clock=lambda: NOW), src


def test_market_buy_walks_book_and_charges_taker_fee():
    ex, _ = paper()
    r = ex.place_order(OrderRequest("btc_jpy", Side.BUY, 0.02))
    assert r.status == "filled" and r.filled_amount == pytest.approx(0.02)
    assert r.avg_price == pytest.approx((0.01 * 10_000_000 + 0.01 * 10_010_000) / 0.02)
    notional = 0.01 * 10_000_000 + 0.01 * 10_010_000
    assert r.fee_jpy == pytest.approx(notional * 0.001)
    bal = ex.get_balances()
    assert bal["btc"] == pytest.approx(0.02)
    assert bal["jpy"] == pytest.approx(1_000_000 - notional * 1.001)


def test_market_sell_walks_bids():
    ex, _ = paper()
    ex.balances["btc"] = 0.05
    r = ex.place_order(OrderRequest("btc_jpy", Side.SELL, 0.02))
    proceeds = 0.01 * 9_990_000 + 0.01 * 9_980_000
    assert r.avg_price == pytest.approx(proceeds / 0.02)
    assert ex.get_balances()["jpy"] == pytest.approx(1_000_000 + proceeds * (1 - 0.001))
    assert ex.get_balances()["btc"] == pytest.approx(0.03)


def test_fallback_to_ticker_with_slippage_when_book_fails():
    ex, src = paper()
    src.book_fails = True
    r = ex.place_order(OrderRequest("btc_jpy", Side.BUY, 0.01))
    assert r.avg_price == pytest.approx(10_000_000 * (1 + 5 / 1e4))


def test_minimums_and_insufficient_balance_rejected():
    ex, _ = paper(jpy=50_000)
    with pytest.raises(ExchangeError, match="below minimum"):
        ex.place_order(OrderRequest("btc_jpy", Side.BUY, 0.0005))
    with pytest.raises(ExchangeError, match="insufficient jpy"):
        ex.place_order(OrderRequest("btc_jpy", Side.BUY, 0.01))  # ~¥100k > ¥50k
    with pytest.raises(ExchangeError, match="insufficient btc"):
        ex.place_order(OrderRequest("btc_jpy", Side.SELL, 0.001))
    ex2 = PaperExchange({"jpy": 1e6}, FakeSource(), clock=lambda: NOW)
    ex2.source.market_rules = lambda s: MarketRules("btc_jpy", 0.0001, 1e-8, 1.0, 5_000.0)  # type: ignore[method-assign]
    with pytest.raises(ExchangeError, match="order value"):
        ex2.place_order(OrderRequest("btc_jpy", Side.BUY, 0.0004))  # ¥4,000 < ¥5,000
    assert ex.orders == {} and ex2.orders == {}
    assert ex.get_balances() == {"jpy": 50_000}


def test_resting_limit_fills_once_ticker_crosses_with_maker_fee():
    ex, src = paper()
    r = ex.place_order(OrderRequest("btc_jpy", Side.BUY, 0.01, 9_900_000.0))
    assert r.status == "open" and r.filled_amount == 0
    # reserved: the resting buy locks JPY, so a second big order is refused
    assert ex.available("jpy") == pytest.approx(1_000_000 - 0.01 * 9_900_000 * 1.001)
    with pytest.raises(ExchangeError, match="insufficient"):
        ex.place_order(OrderRequest("btc_jpy", Side.BUY, 0.0915, 9_900_000.0))  # 905,850 x 1.001 > 900,901 free
    assert ex.get_order(r.order_id, "btc_jpy").status == "open"
    src.bid, src.ask = 9_880_000.0, 9_895_000.0
    r2 = ex.get_order(r.order_id, "btc_jpy")
    assert r2.status == "filled" and r2.avg_price == 9_900_000.0
    assert r2.fee_jpy == pytest.approx(0.01 * 9_900_000 * 0.0005)
    assert ex.get_balances()["btc"] == pytest.approx(0.01)
    assert ex.get_balances()["jpy"] == pytest.approx(1_000_000 - 99_000 * 1.0005)


def test_resting_sell_filled_via_open_orders():
    ex, src = paper()
    ex.balances["btc"] = 0.01
    r = ex.place_order(OrderRequest("btc_jpy", Side.SELL, 0.01, 10_100_000.0))
    assert [o.order_id for o in ex.open_orders("btc_jpy")] == [r.order_id]
    src.bid, src.ask = 10_100_000.0, 10_110_000.0
    assert ex.open_orders() == []
    assert ex.get_order(r.order_id, "btc_jpy").status == "filled"


def test_marketable_limit_partially_fills_up_to_limit_and_rests_rest():
    ex, _ = paper()
    r = ex.place_order(OrderRequest("btc_jpy", Side.BUY, 0.05, 10_010_000.0))
    assert r.status == "partially_filled" and r.filled_amount == pytest.approx(0.03)
    assert r.avg_price == pytest.approx((0.01 * 10_000_000 + 0.02 * 10_010_000) / 0.03)
    ex.cancel_order(r.order_id, "btc_jpy")
    r2 = ex.get_order(r.order_id, "btc_jpy")
    assert r2.status == "cancelled" and r2.filled_amount == pytest.approx(0.03)
    assert ex.available("jpy") == pytest.approx(ex.get_balances()["jpy"])  # nothing reserved after cancel
    with pytest.raises(ExchangeError):
        ex.cancel_order(r.order_id, "btc_jpy")


def test_post_only_that_would_take_is_cancelled():
    ex, _ = paper()
    r = ex.place_order(OrderRequest("btc_jpy", Side.BUY, 0.01, 10_000_000.0, post_only=True))
    assert r.status == "cancelled" and r.filled_amount == 0
    assert ex.get_balances() == {"jpy": 1_000_000}
    r2 = ex.place_order(OrderRequest("btc_jpy", Side.BUY, 0.01, 9_000_000.0, post_only=True))
    assert r2.status == "open"


def test_persistence_round_trip_keeps_balances_and_resting_orders():
    ex, src = paper()
    ex.place_order(OrderRequest("btc_jpy", Side.BUY, 0.01))
    rest = ex.place_order(OrderRequest("btc_jpy", Side.BUY, 0.01, 9_000_000.0))
    blob = json.dumps(ex.to_dict())
    ex2 = PaperExchange.from_dict(json.loads(blob), src, clock=lambda: NOW)
    assert ex2.get_balances() == pytest.approx(ex.get_balances())
    assert [o.order_id for o in ex2.open_orders()] == [rest.order_id]
    nxt = ex2.place_order(OrderRequest("btc_jpy", Side.BUY, 0.001))
    assert nxt.order_id not in (rest.order_id,) and nxt.order_id == "paper-3"
    src.bid, src.ask = 8_990_000.0, 8_995_000.0
    assert ex2.get_order(rest.order_id, "btc_jpy").status == "filled"
    assert ex2.get_balances()["btc"] == pytest.approx(0.021)


def test_works_with_netting_executor():
    from coinbot.live.execution import NettingExecutor, PendingOrder
    from coinbot.portfolio.sleeve import Sleeve

    ex, _ = paper()
    sleeves = {"a": Sleeve("a", Style.CONSERVATIVE, 500_000, ["btc_jpy"])}
    runner = NettingExecutor(ex, ExecutionConfig(order_timeout_seconds=0), RiskConfig(), sleep=lambda s: None)
    rep = runner.execute([PendingOrder("a", "btc_jpy", 0.02)], sleeves, NOW)
    assert len(rep.exchange_orders) == 1 and rep.exchange_orders[0].status == "filled"
    assert sleeves["a"].qty("btc_jpy") == pytest.approx(0.02)
    assert ex.get_balances()["btc"] == pytest.approx(0.02)
