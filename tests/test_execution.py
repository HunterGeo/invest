from datetime import datetime, timezone

import pytest

from coinbot.config import ExecutionConfig, RiskConfig
from coinbot.core.types import OrderRequest, OrderResult, Side, Style, Ticker
from coinbot.exchange.base import Exchange, MarketRules
from coinbot.live.execution import NettingExecutor, PendingOrder
from coinbot.portfolio.sleeve import Sleeve

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


class FakeExchange(Exchange):
    name = "fake"

    def __init__(self, price=10_000_000.0, fee=0.001, min_amount=0.001, fill_ratio=1.0):
        self.price = price
        self.fee = fee
        self.min_amount = min_amount
        self.fill_ratio = fill_ratio
        self.orders: list[OrderRequest] = []
        self.results: dict[str, OrderResult] = {}
        self.bal = {"jpy": 1e9, "btc": 100.0}

    def market_rules(self, symbol):
        return MarketRules(symbol, self.min_amount, 1e-8, 1.0, 500.0, 0.0, self.fee)

    def get_ticker(self, symbol):
        return Ticker(symbol, self.price, self.price - 500, self.price + 500, NOW)

    def get_balances(self):
        return dict(self.bal)

    def place_order(self, req):
        self.orders.append(req)
        px = req.price or self.price
        filled = req.amount * self.fill_ratio
        status = "filled" if self.fill_ratio >= 1 else "partially_filled"
        r = OrderResult(str(len(self.orders)), req.symbol, req.side, req.amount, filled, px, filled * px * self.fee, status)
        self.results[r.order_id] = r
        return r

    def cancel_order(self, order_id, symbol):
        self.results[order_id].status = "cancelled"

    def get_order(self, order_id, symbol):
        return self.results[order_id]

    def open_orders(self, symbol=None):
        return []


def _sleeves():
    a = Sleeve("a", Style.CONSERVATIVE, 1_000_000, ["btc_jpy"])
    b = Sleeve("b", Style.AGGRESSIVE, 1_000_000, ["btc_jpy"])
    return {"a": a, "b": b}


def _ex(ex, max_order_jpy=1e9, **kw):
    return NettingExecutor(
        ex, ExecutionConfig(order_timeout_seconds=0, **kw), RiskConfig(max_order_jpy=max_order_jpy), sleep=lambda s: None
    )


def test_buy_single_sleeve_sends_one_order():
    ex = FakeExchange()
    sl = _sleeves()
    rep = _ex(ex).execute([PendingOrder("a", "btc_jpy", 0.05)], sl, NOW)
    assert len(ex.orders) == 1 and ex.orders[0].side == Side.BUY
    assert sl["a"].qty("btc_jpy") == pytest.approx(0.05)
    assert sl["a"].cash < 1_000_000 - 0.05 * 10_000_000
    assert not rep.remaining


def test_opposite_orders_cross_internally_without_exchange_order():
    ex = FakeExchange()
    sl = _sleeves()
    ex0 = _ex(ex)
    ex0.execute([PendingOrder("b", "btc_jpy", 0.05)], sl, NOW)
    n_orders = len(ex.orders)
    rep = ex0.execute([PendingOrder("a", "btc_jpy", 0.05), PendingOrder("b", "btc_jpy", -0.05)], sl, NOW)
    assert len(ex.orders) == n_orders  # fully netted
    assert sl["a"].qty("btc_jpy") == pytest.approx(0.05)
    assert sl["b"].qty("btc_jpy") == pytest.approx(0.0)
    assert all(f.fee_jpy == 0 for f in rep.fills)


def test_partial_net_and_pro_rata_allocation():
    ex = FakeExchange()
    sl = _sleeves()
    ex0 = _ex(ex)
    ex0.execute([PendingOrder("b", "btc_jpy", 0.02)], sl, NOW)
    rep = ex0.execute([PendingOrder("a", "btc_jpy", 0.05), PendingOrder("b", "btc_jpy", -0.02)], sl, NOW)
    assert ex.orders[-1].side == Side.BUY and ex.orders[-1].amount == pytest.approx(0.03)
    assert sl["a"].qty("btc_jpy") == pytest.approx(0.05)
    assert sl["b"].qty("btc_jpy") == pytest.approx(0.0)
    assert not rep.remaining


def test_below_minimum_stays_pending():
    ex = FakeExchange(min_amount=0.005)
    sl = _sleeves()
    rep = _ex(ex).execute([PendingOrder("a", "btc_jpy", 0.001)], sl, NOW)
    assert not ex.orders
    assert len(rep.remaining) == 1 and rep.remaining[0].qty == pytest.approx(0.001)


def test_partial_fill_leaves_remainder_pending():
    ex = FakeExchange(fill_ratio=0.5)
    sl = _sleeves()
    rep = _ex(ex).execute([PendingOrder("a", "btc_jpy", 0.04)], sl, NOW)
    assert sl["a"].qty("btc_jpy") == pytest.approx(0.02)
    assert rep.remaining[0].qty == pytest.approx(0.02)


def test_sell_clamped_to_holdings():
    ex = FakeExchange()
    sl = _sleeves()
    ex0 = _ex(ex)
    ex0.execute([PendingOrder("a", "btc_jpy", 0.01)], sl, NOW)
    ex0.execute([PendingOrder("a", "btc_jpy", -5.0)], sl, NOW)
    assert ex.orders[-1].amount == pytest.approx(0.01)
    assert sl["a"].qty("btc_jpy") == 0.0


def test_price_deviation_guard_blocks_order():
    ex = FakeExchange()
    sl = _sleeves()
    rep = _ex(ex, limit_offset_bps=500).execute([PendingOrder("a", "btc_jpy", 0.01)], sl, NOW)
    assert not ex.orders and rep.remaining  # 5% offset > 2% max deviation


def test_max_order_jpy_clamps_and_keeps_rest_pending():
    ex = FakeExchange()
    sl = _sleeves()
    rep = _ex(ex, max_order_jpy=100_000).execute([PendingOrder("a", "btc_jpy", 0.05)], sl, NOW)
    assert ex.orders[0].amount * 10_000_500 <= 100_000 + 1
    assert rep.remaining and rep.remaining[0].qty > 0.03


# --------------------------------------------------------------------------- uncertain orders
from coinbot.exchange.base import OrderStateUnknown  # noqa: E402


class FlakyExchange(FakeExchange):
    """place_order raises OrderStateUnknown; ``reached`` says whether it really got there."""

    def __init__(self, reached: bool, **kw):
        super().__init__(**kw)
        self.reached = reached
        self.flaky = True
        self.lost: OrderResult | None = None

    def place_order(self, req):
        if self.flaky:
            self.flaky = False
            if self.reached:
                self.lost = super().place_order(req)
            raise OrderStateUnknown("timeout")
        return super().place_order(req)

    def find_recent_order(self, symbol, side, amount, since):
        return self.lost if self.reached else None


def test_uncertain_order_found_is_booked_not_resent():
    ex = FlakyExchange(reached=True)
    sl = _sleeves()
    exe = _ex(ex)
    rep1 = exe.execute([PendingOrder("a", "btc_jpy", 0.03)], sl, NOW)
    assert sl["a"].qty("btc_jpy") == 0.0 and rep1.remaining  # nothing booked yet, kept pending
    rep2 = exe.execute(rep1.remaining, sl, NOW)
    assert len(ex.orders) == 1  # the lost order was found, NOT re-sent
    assert sl["a"].qty("btc_jpy") == pytest.approx(0.03)
    assert not rep2.remaining


def test_uncertain_order_not_found_blocks_then_resumes():
    ex = FlakyExchange(reached=False)
    sl = _sleeves()
    t = [0.0]
    exe = NettingExecutor(
        ex, ExecutionConfig(order_timeout_seconds=0), RiskConfig(max_order_jpy=1e9),
        sleep=lambda s: None, clock=lambda: t[0],
    )
    rep = exe.execute([PendingOrder("a", "btc_jpy", 0.03)], sl, NOW)
    for _ in range(3):  # checked repeatedly but too soon: still blocked
        rep = exe.execute(rep.remaining, sl, NOW)
    assert not ex.orders and rep.remaining
    t[0] = 200.0  # enough checks and time -> safe to resend
    rep = exe.execute(rep.remaining, sl, NOW)
    assert len(ex.orders) == 1 and sl["a"].qty("btc_jpy") == pytest.approx(0.03)
