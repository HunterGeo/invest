"""CoincheckExchange tests — all HTTP is faked; nothing touches the network."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import threading
from datetime import datetime, timezone

import pandas as pd
import pytest
import requests

from coinbot.core.types import OrderRequest, Side
from coinbot.exchange.base import ExchangeError, MarketRules
from coinbot.exchange.coincheck import CoincheckExchange, NonceGenerator, OrderStateUnknown, sign
from coinbot.exchange.common import fmt_decimal

KEY, SECRET = "test-key", "test-secret"
BASE = "https://coincheck.com"


class FakeResponse:
    def __init__(self, status_code=200, payload=None, headers=None):
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class FakeSession:
    """Routes (METHOD, path-without-query) -> list of responses (or exceptions), FIFO;
    the last response for a route is repeated."""

    def __init__(self, routes=None):
        self.routes: dict[tuple[str, str], list] = {k: list(v) for k, v in (routes or {}).items()}
        self.calls: list[dict] = []

    def add(self, method, path, *responses):
        self.routes.setdefault((method, path), []).extend(responses)

    def request(self, method, url, headers=None, data=None, timeout=None):
        self.calls.append({"method": method, "url": url, "headers": dict(headers or {}), "data": data, "timeout": timeout})
        path = url[len(BASE):].split("?")[0]
        q = self.routes.get((method, path))
        if not q:
            raise AssertionError(f"unexpected request {method} {url}")
        r = q.pop(0) if len(q) > 1 else q[0]
        if isinstance(r, Exception):
            raise r
        return r


def make(session, keys=True, **kw):
    kw.setdefault("public_interval", 0)
    kw.setdefault("private_interval", 0)
    kw.setdefault("order_interval", 0)
    kw.setdefault("order_detail_interval", 0)
    kw.setdefault("sleep", lambda s: None)
    kw.setdefault("fill_settle_delay", 0)
    return CoincheckExchange(KEY if keys else None, SECRET if keys else None, session=session, **kw)


TICKER = {"last": 9774938.0, "bid": 9772955.0, "ask": 9773530.0, "high": 1.0, "low": 1.0, "volume": 1.0, "timestamp": 1796130500}


# ---------------------------------------------------------------------------- signing
def test_signature_get_with_query_matches_hand_computed_hmac():
    s = FakeSession({("GET", "/api/exchange/orders/transactions_pagination"): [FakeResponse(200, {"success": True, "data": []})]})
    ex = make(s, nonce=NonceGenerator(clock_us=lambda: 1700000000000001))
    assert ex.get_fills() == []
    call = s.calls[0]
    url = f"{BASE}/api/exchange/orders/transactions_pagination?limit=100&order=desc"
    assert call["url"] == url
    h = call["headers"]
    assert h["ACCESS-KEY"] == KEY
    assert h["ACCESS-NONCE"] == "1700000000000001"
    # computed with: printf '%s' "<nonce><url>" | openssl dgst -sha256 -hmac test-secret
    assert h["ACCESS-SIGNATURE"] == "c5d609831fa49a5f7756a18b39102e1d9df849d251de4d4077308023f4c5a224"
    assert call["data"] is None
    assert "Content-Type" not in h


def test_signature_post_signs_exact_json_body():
    s = FakeSession({("POST", "/api/exchange/orders"): [FakeResponse(200, {"success": True, "id": 12345})]})
    ex = make(s, nonce=NonceGenerator(clock_us=lambda: 1700000000000001))
    res = ex.place_order(OrderRequest("btc_jpy", Side.BUY, 0.0123456789, 9750000.4))
    assert res.order_id == "12345" and res.status == "open"
    call = s.calls[0]
    body = '{"pair":"btc_jpy","order_type":"buy","rate":"9750000","amount":"0.01234567"}'
    assert call["url"] == f"{BASE}/api/exchange/orders"
    assert call["data"] == body.encode()
    assert call["headers"]["Content-Type"] == "application/json"
    assert call["headers"]["ACCESS-SIGNATURE"] == "5be496c1d71ccf2a2ebceda02261a4bf4a54f799ea653cdee2f882a427102113"
    # and the helper agrees with an independent hmac computation
    exp = hmac.new(SECRET.encode(), f"1700000000000001{BASE}/api/exchange/orders{body}".encode(), hashlib.sha256).hexdigest()
    assert sign(SECRET, 1700000000000001, f"{BASE}/api/exchange/orders", body) == exp


def test_public_requests_are_unsigned():
    s = FakeSession({("GET", "/api/ticker"): [FakeResponse(200, TICKER)]})
    t = make(s, keys=False).get_ticker("btc_jpy")
    assert (t.bid, t.ask, t.last) == (9772955.0, 9773530.0, 9774938.0)
    assert t.time == datetime.fromtimestamp(1796130500, tz=timezone.utc)
    assert s.calls[0]["url"] == f"{BASE}/api/ticker?pair=btc_jpy"
    assert not any(k.startswith("ACCESS") for k in s.calls[0]["headers"])


def test_private_call_without_keys_raises_before_http():
    s = FakeSession()
    ex = make(s, keys=False)
    for fn in (ex.get_balances, lambda: ex.get_order("1", "btc_jpy"), lambda: ex.open_orders(),
               lambda: ex.place_order(OrderRequest("btc_jpy", Side.BUY, 0.01, 1e7)), lambda: ex.cancel_order("1", "btc_jpy")):
        with pytest.raises(ExchangeError, match="key/secret missing"):
            fn()
    assert s.calls == []
    r = repr(make(FakeSession()))
    assert SECRET not in r and KEY not in r


# ---------------------------------------------------------------------------- nonce
def test_nonce_strictly_increasing_under_threads_even_with_frozen_clock():
    for clock in (lambda: 1_000, None):
        gen = NonceGenerator(clock_us=clock) if clock else NonceGenerator()
        per_thread: list[list[int]] = [[] for _ in range(8)]

        def work(i):
            for _ in range(2000):
                per_thread[i].append(gen.next())

        ts = [threading.Thread(target=work, args=(i,)) for i in range(8)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        allv = [n for lst in per_thread for n in lst]
        assert len(set(allv)) == len(allv) == 16000
        for lst in per_thread:
            assert all(b > a for a, b in zip(lst, lst[1:]))


def test_nonce_uses_microsecond_clock_and_never_goes_back():
    vals = iter([500, 400, 400, 900])
    gen = NonceGenerator(clock_us=lambda: next(vals))
    assert [gen.next() for _ in range(4)] == [500, 501, 502, 900]


# ---------------------------------------------------------------------------- order params
def _order_session():
    s = FakeSession()
    s.add("POST", "/api/exchange/orders", FakeResponse(200, {"success": True, "id": 1}))
    s.add("GET", "/api/ticker", FakeResponse(200, TICKER))
    return s


def _posted(s):
    return [json.loads(c["data"]) for c in s.calls if c["method"] == "POST"]


@pytest.mark.parametrize(
    "req, expected",
    [
        (OrderRequest("btc_jpy", Side.BUY, 0.0123456789, 9750000.7), {"order_type": "buy", "rate": "9750000", "amount": "0.01234567"}),
        (OrderRequest("btc_jpy", Side.SELL, 0.01, 9750000.2), {"order_type": "sell", "rate": "9750001", "amount": "0.01"}),
        (OrderRequest("eth_jpy", Side.BUY, 0.1 + 0.2, 273000.0), {"order_type": "buy", "rate": "273000", "amount": "0.3"}),
        (OrderRequest("btc_jpy", Side.BUY, 0.00105, 1e7), {"order_type": "buy", "rate": "10000000", "amount": "0.00105"}),
        (OrderRequest("xrp_jpy", Side.SELL, 10.129, 152.1234, post_only=True),
         {"order_type": "sell", "rate": "152.124", "amount": "10.12", "time_in_force": "post_only"}),
        (OrderRequest("shib_jpy", Side.BUY, 1234567.8, 0.00066949), {"order_type": "buy", "rate": "0.000669", "amount": "1234567"}),
        (OrderRequest("avax_jpy", Side.BUY, 1.26, 1059.389), {"order_type": "buy", "rate": "1059.38", "amount": "1.2"}),
        (OrderRequest("btc_jpy", Side.SELL, 0.0020000001), {"order_type": "market_sell", "amount": "0.002"}),
        # market buy: amount (base) * ask, rounded down to whole yen
        (OrderRequest("btc_jpy", Side.BUY, 0.001), {"order_type": "market_buy", "market_buy_amount": "9773"}),
    ],
)
def test_order_param_mapping_and_formatting(req, expected):
    s = _order_session()
    make(s).place_order(req)
    body = _posted(s)[0]
    assert body == {"pair": req.symbol, **expected}
    raw = s.calls[-1]["data"].decode()
    assert "e-" not in raw and "e+" not in raw  # no scientific notation anywhere


def test_orders_below_minimum_are_rejected_locally():
    s = _order_session()
    ex = make(s)
    with pytest.raises(ExchangeError, match="below minimum"):
        ex.place_order(OrderRequest("btc_jpy", Side.BUY, 0.0009, 1e7))  # < 0.001 BTC
    with pytest.raises(ExchangeError, match="minimum order value"):
        ex.place_order(OrderRequest("xrp_jpy", Side.BUY, 2.0, 150.0))  # ¥300 < ¥500
    with pytest.raises(ExchangeError, match="post_only"):
        ex.place_order(OrderRequest("btc_jpy", Side.BUY, 0.01, None, post_only=True))
    assert _posted(s) == []


def test_fmt_decimal():
    assert fmt_decimal(1e-8, 8) == "0.00000001"
    assert fmt_decimal(0.1 + 0.2, 8) == "0.3"
    assert fmt_decimal(123456789.0, 0) == "123456789"
    assert fmt_decimal(0.0123456789, 8, round_down=True) == "0.01234567"
    assert fmt_decimal(2.675, 2) == "2.68"  # repr-based (2.675 is 2.67499.. as a binary float)
    assert fmt_decimal(0.000001, 6) == "0.000001" and fmt_decimal(-0.0, 2) == "0"


def test_rules_table_and_override():
    ex = make(FakeSession(), rules_override={"btc_jpy": {"price_tick": 5.0}, "new_jpy": {"min_amount": 1, "amount_step": 1, "price_tick": 0.1}})
    r = ex.market_rules("btc_jpy")
    assert (r.min_amount, r.amount_step, r.price_tick, r.min_notional_jpy, r.taker_fee) == (0.001, 1e-8, 5.0, 500.0, 0.0)
    assert ex.market_rules("etc_jpy").taker_fee == pytest.approx(0.001)
    assert ex.market_rules("etc_jpy").maker_fee == pytest.approx(0.0005)
    assert ex.market_rules("new_jpy").price_tick == 0.1
    full = MarketRules("btc_jpy", 1, 1, 1)
    assert make(FakeSession(), rules_override={"btc_jpy": full}).market_rules("btc_jpy") is full
    with pytest.raises(ExchangeError):
        ex.market_rules("zzz_jpy")


def test_fetch_trading_fees_percent_to_fraction():
    s = FakeSession({("GET", "/api/accounts"): [FakeResponse(200, {"success": True, "exchange_fees": {
        "btc_jpy": {"maker_fee_rate": "0.0", "taker_fee_rate": "0.0"},
        "etc_jpy": {"maker_fee_rate": "0.05", "taker_fee_rate": "0.1"},
    }})]})
    ex = make(s)
    fees = ex.fetch_trading_fees()
    assert fees["etc_jpy"] == {"maker": pytest.approx(0.0005), "taker": pytest.approx(0.001)}
    assert ex.market_rules("etc_jpy").taker_fee == pytest.approx(0.001)
    assert ex.market_rules("btc_jpy").taker_fee == 0.0


# ---------------------------------------------------------------------------- order status
def _fill(fid, oid, btc, rate, fee, fee_cur="JPY", side="buy", t="2026-12-01T10:00:05.000Z", pair="btc_jpy"):
    return {"id": fid, "order_id": oid, "created_at": t, "funds": {"btc": str(btc), "jpy": str(-btc * rate)},
            "pair": pair, "rate": str(rate), "fee_currency": fee_cur, "fee": str(fee), "liquidity": "T", "side": side}


def _order_detail(status, executed="0", amount="0.03", order_type="buy", **extra):
    return {"success": True, "id": 49, "pair": "btc_jpy", "status": status, "order_type": order_type, "rate": "10000000.0",
            "amount": amount, "executed_amount": executed, "created_at": "2026-12-01T10:00:00.000Z", **extra}


@pytest.mark.parametrize(
    "raw, mapped",
    [("NEW", "open"), ("WAITING_FOR_TRIGGER", "open"), ("PARTIALLY_FILLED", "partially_filled"), ("FILLED", "filled"),
     ("CANCELED", "cancelled"), ("EXPIRED", "cancelled"), ("PARTIALLY_FILLED_CANCELED", "cancelled"),
     ("PARTIALLY_FILLED_EXPIRED", "cancelled")],
)
def test_status_mapping(raw, mapped):
    s = FakeSession()
    s.add("GET", "/api/exchange/orders/49", FakeResponse(200, _order_detail(raw)))
    s.add("GET", "/api/exchange/orders/transactions_pagination", FakeResponse(200, {"success": True, "data": []}))
    assert make(s).get_order("49", "btc_jpy").status == mapped


def test_avg_price_and_fee_aggregated_from_fills_incl_non_jpy_fee():
    s = FakeSession()
    s.add("GET", "/api/exchange/orders/49", FakeResponse(200, _order_detail("PARTIALLY_FILLED", executed="0.02")))
    s.add("GET", "/api/exchange/orders/transactions_pagination", FakeResponse(200, {"success": True, "data": [
        _fill(3, 50, 0.5, 9_000_000, 10),  # other order: ignored
        _fill(2, 49, 0.01, 10_010_000, 0.00001, fee_cur="BTC"),  # fee in BTC -> * rate
        _fill(1, 49, 0.01, 10_000_000, 15.0),
    ]}))
    r = make(s).get_order("49", "btc_jpy")
    assert r.status == "partially_filled" and r.side == Side.BUY
    assert r.requested_amount == pytest.approx(0.03)
    assert r.filled_amount == pytest.approx(0.02)
    assert r.avg_price == pytest.approx(10_005_000)
    assert r.fee_jpy == pytest.approx(15.0 + 0.00001 * 10_010_000)


def test_filled_without_fills_falls_back_to_executed_amount():
    s = FakeSession()
    s.add("GET", "/api/exchange/orders/49", FakeResponse(200, _order_detail(
        "FILLED", executed="0.002", amount=None, order_type="market_buy", market_buy_amount="20000",
        executed_market_buy_amount="19990", taker_fee_rate="0.1")))
    s.add("GET", "/api/exchange/orders/transactions_pagination", FakeResponse(200, {"success": True, "data": []}))
    r = make(s, rules_override={"btc_jpy": {"taker_fee": 0.001}}).get_order("49", "btc_jpy")
    assert r.status == "filled" and r.filled_amount == pytest.approx(0.002)
    assert r.avg_price == pytest.approx(19990 / 0.002)
    assert r.fee_jpy == pytest.approx(19990 * 0.001)
    assert r.raw["fee_estimated"]


def test_fills_paginate_until_older_than_order():
    page1 = [_fill(200 - i, 999, 0.001, 1e7, 0, t="2026-12-01T12:00:00Z") for i in range(99)] + [_fill(101, 49, 0.01, 1e7, 1.0)]
    page2 = [_fill(100, 49, 0.01, 1.002e7, 1.0), _fill(99, 7, 0.01, 1e7, 1.0, t="2026-11-01T00:00:00Z")]
    s = FakeSession()
    s.add("GET", "/api/exchange/orders/49", FakeResponse(200, _order_detail("FILLED", executed="0.02")))
    s.add("GET", "/api/exchange/orders/transactions_pagination",
          FakeResponse(200, {"success": True, "data": page1}), FakeResponse(200, {"success": True, "data": page2}))
    r = make(s).get_order("49", "btc_jpy")
    assert r.filled_amount == pytest.approx(0.02) and r.fee_jpy == pytest.approx(2.0)
    assert r.avg_price == pytest.approx(1.001e7)
    tx = [c["url"] for c in s.calls if "transactions" in c["url"]]
    assert tx[1].endswith("starting_after=101")


def test_open_orders_and_cancel():
    s = FakeSession()
    s.add("GET", "/api/exchange/orders/opens", FakeResponse(200, {"success": True, "orders": [
        {"id": 202835, "order_type": "buy", "rate": 26890, "pair": "btc_jpy", "pending_amount": "0.5527",
         "pending_market_buy_amount": None, "stop_loss_rate": None, "created_at": "2026-12-01T10:00:00.000Z"},
        {"id": 202836, "order_type": "sell", "rate": 26990, "pair": "eth_jpy", "pending_amount": "1.0",
         "pending_market_buy_amount": None, "stop_loss_rate": None, "created_at": "2026-12-01T10:00:00.000Z"}]}))
    s.add("DELETE", "/api/exchange/orders/202835", FakeResponse(200, {"success": True, "id": 202835}))
    ex = make(s)
    oo = ex.open_orders("btc_jpy")
    assert [(o.order_id, o.side, o.requested_amount, o.status) for o in oo] == [("202835", Side.BUY, 0.5527, "open")]
    assert len(ex.open_orders()) == 2
    ex.cancel_order("202835", "btc_jpy")
    assert s.calls[-1]["method"] == "DELETE" and s.calls[-1]["data"] is None


# ---------------------------------------------------------------------------- balances
def test_balances_are_available_plus_reserved():
    s = FakeSession({("GET", "/api/accounts/balance"): [FakeResponse(200, {
        "success": True, "jpy": "0.8401", "btc": "7.75052654", "jpy_reserved": "3000.0", "btc_reserved": "3.5002",
        "jpy_lending": "0", "jpy_lend_in_use": "0", "jpy_lent": "0", "jpy_debt": "0", "jpy_tsumitate": "100.0",
        "btc_lending": "0.1", "btc_lend_in_use": "0", "btc_lent": "0", "btc_debt": "0", "btc_tsumitate": "0",
        "eth": "1.5", "eth_reserved": "0.0"})]})
    bal = make(s).get_balances()
    assert bal == {"jpy": pytest.approx(3000.8401), "btc": pytest.approx(11.25072654), "eth": pytest.approx(1.5)}


# ---------------------------------------------------------------------------- retries
def test_get_retried_on_503_and_429_with_fresh_nonce():
    sleeps = []
    s = FakeSession()
    s.add("GET", "/api/accounts/balance", FakeResponse(503, None), FakeResponse(429, {"success": False, "error": "too_many_requests"}),
          FakeResponse(200, {"success": True, "jpy": "1", "jpy_reserved": "2"}))
    ex = make(s, sleep=sleeps.append, backoff=0.5)
    assert ex.get_balances() == {"jpy": 3.0}
    assert len(s.calls) == 3
    nonces = [int(c["headers"]["ACCESS-NONCE"]) for c in s.calls]
    assert nonces == sorted(set(nonces))
    assert sleeps[:2] == [0.5, 1.0]


def test_get_retried_on_network_error_then_gives_up():
    s = FakeSession({("GET", "/api/ticker"): [requests.ConnectionError("boom")]})
    with pytest.raises(ExchangeError) as ei:
        make(s, max_retries=2).get_ticker("btc_jpy")
    assert ei.value.retryable and len(s.calls) == 3


@pytest.mark.parametrize("failure", [requests.Timeout("read timed out"), requests.ConnectionError("reset"),
                                     requests.exceptions.ChunkedEncodingError("broken"), FakeResponse(503, None),
                                     FakeResponse(500, {"success": False}), FakeResponse(200, None)])
def test_post_order_never_retried_and_flags_unknown_state(failure):
    s = FakeSession({("POST", "/api/exchange/orders"): [failure, FakeResponse(200, {"success": True, "id": 1})]})
    with pytest.raises(OrderStateUnknown) as ei:
        make(s).place_order(OrderRequest("btc_jpy", Side.BUY, 0.01, 1e7))
    assert ei.value.retryable is False and "find_recent_order" in str(ei.value)
    assert isinstance(ei.value, ExchangeError)
    assert len(s.calls) == 1


def test_post_order_429_not_retried_but_marked_retryable():
    s = FakeSession({("POST", "/api/exchange/orders"): [FakeResponse(429, {"success": False, "error": "too_many_requests"})]})
    with pytest.raises(ExchangeError) as ei:
        make(s).place_order(OrderRequest("btc_jpy", Side.BUY, 0.01, 1e7))
    assert ei.value.retryable and not isinstance(ei.value, OrderStateUnknown) and len(s.calls) == 1


def test_api_error_and_401_not_retried():
    s = FakeSession({("POST", "/api/exchange/orders"): [FakeResponse(200, {"success": False, "error": "Amount is too small"})],
                     ("GET", "/api/accounts/balance"): [FakeResponse(401, {"success": False, "error": "invalid authentication"})]})
    ex = make(s)
    with pytest.raises(ExchangeError, match="too small") as ei:
        ex.place_order(OrderRequest("btc_jpy", Side.BUY, 0.01, 1e7))
    assert not ei.value.retryable
    with pytest.raises(ExchangeError, match="401"):
        ex.get_balances()
    assert len(s.calls) == 2


def test_private_requests_logged_without_secrets(caplog):
    s = FakeSession({("GET", "/api/accounts/balance"): [FakeResponse(200, {"success": True, "jpy": "1"})]})
    with caplog.at_level(logging.DEBUG, logger="coinbot"):
        make(s).get_balances()
    text = caplog.text
    assert "GET /api/accounts/balance -> 200" in text
    sig = s.calls[0]["headers"]["ACCESS-SIGNATURE"]
    assert SECRET not in text and KEY not in text and sig not in text


# ---------------------------------------------------------------------------- reconciliation
def test_find_recent_order_via_open_orders_and_fills():
    since = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
    s = FakeSession()
    s.add("GET", "/api/exchange/orders/opens", FakeResponse(200, {"success": True, "orders": [
        {"id": 5, "order_type": "buy", "rate": 1e7, "pair": "btc_jpy", "pending_amount": "0.01", "created_at": "2026-12-01T09:00:00Z"},
        {"id": 6, "order_type": "sell", "rate": 1e7, "pair": "btc_jpy", "pending_amount": "0.01", "created_at": "2026-12-01T10:00:01Z"},
        {"id": 7, "order_type": "buy", "rate": 1e7, "pair": "btc_jpy", "pending_amount": "0.01", "created_at": "2026-12-01T10:00:01Z"},
    ]}))
    s.add("GET", "/api/exchange/orders/7", FakeResponse(200, {**_order_detail("NEW", executed="0", amount="0.01"), "id": 7}))
    ex = make(s)
    r = ex.find_recent_order("btc_jpy", Side.BUY, 0.01, since)
    assert r is not None and r.order_id == "7" and r.status == "open"

    # not open any more, but filled -> found through fills
    s2 = FakeSession()
    s2.add("GET", "/api/exchange/orders/opens", FakeResponse(200, {"success": True, "orders": []}))
    s2.add("GET", "/api/exchange/orders/transactions_pagination", FakeResponse(200, {"success": True, "data": [
        _fill(11, 88, 0.01, 1e7, 0, t="2026-12-01T10:00:02Z"), _fill(10, 87, 0.01, 1e7, 0, side="sell", t="2026-12-01T10:00:02Z")]}))
    s2.add("GET", "/api/exchange/orders/88", FakeResponse(200, {**_order_detail("FILLED", executed="0.01", amount="0.01"), "id": 88}))
    r2 = make(s2).find_recent_order("btc_jpy", "buy", 0.01, since)
    assert r2 is not None and r2.order_id == "88" and r2.status == "filled" and r2.filled_amount == pytest.approx(0.01)

    s3 = FakeSession()
    s3.add("GET", "/api/exchange/orders/opens", FakeResponse(200, {"success": True, "orders": []}))
    s3.add("GET", "/api/exchange/orders/transactions_pagination", FakeResponse(200, {"success": True, "data": []}))
    assert make(s3).find_recent_order("btc_jpy", Side.BUY, 0.01, since) is None


# ---------------------------------------------------------------------------- market data
def test_candles_drop_forming_row_and_sort_ascending():
    rows = [[1796130000, 5.0, 6.0, 4.0, 5.5, 1.0],  # 13:00 forming
            [1796126400, 4.0, 5.0, 3.0, 4.5, 2.0],  # 12:00
            [1796122800, 3.0, 4.0, 2.0, 3.5, 3.0]]  # 11:00
    s = FakeSession({("GET", "/api/charts/candle_rates"): [FakeResponse(200, rows)]})
    now = pd.Timestamp("2026-12-01 13:19", tz="UTC")
    df = make(s, keys=False).get_candles("btc_jpy", 3600, 2, now=now)
    assert "unit=3600" in s.calls[0]["url"] and "limit=2" in s.calls[0]["url"] and "market=coincheck" in s.calls[0]["url"]
    assert list(df.index) == [pd.Timestamp("2026-12-01 11:00", tz="UTC"), pd.Timestamp("2026-12-01 12:00", tz="UTC")]
    assert df.index.name == "time" and list(df.columns) == ["open", "high", "low", "close", "volume"]
    assert df["close"].tolist() == [3.5, 4.5] and all(str(t) == "float64" for t in df.dtypes)
    # at 14:00 the 13:00 bar has closed
    s.routes[("GET", "/api/charts/candle_rates")] = [FakeResponse(200, rows)]
    df2 = make(s, keys=False).get_candles("btc_jpy", 3600, 300, now=pd.Timestamp("2026-12-01 14:00", tz="UTC"))
    assert len(df2) == 3
    with pytest.raises(ValueError):
        make(s, keys=False).get_candles("btc_jpy", 1800)


def test_order_book_and_exchange_status():
    s = FakeSession()
    s.add("GET", "/api/order_books", FakeResponse(200, {"asks": [["101.0", "0.5"], ["100.0", "1"]], "bids": [["98.0", "2"], ["99.0", "0.1"]]}))
    s.add("GET", "/api/exchange_status", FakeResponse(200, {"exchange_status": [
        {"pair": "btc_jpy", "status": "available", "timestamp": 1, "availability": {"order": True, "market_order": True, "cancel": True}},
        {"pair": "dai_jpy", "status": "stop", "timestamp": 1, "availability": {"order": False, "market_order": False, "cancel": False}}]}))
    ex = make(s, keys=False)
    ob = ex.get_order_book("btc_jpy")
    assert ob.asks == [(100.0, 1.0), (101.0, 0.5)] and ob.bids == [(99.0, 0.1), (98.0, 2.0)]
    assert ob.best_ask == 100.0 and ob.best_bid == 99.0
    assert ex.is_trading_available("btc_jpy", market_order=True)
    assert not ex.is_trading_available("dai_jpy")


def test_rate_limiter_spaces_calls():
    from coinbot.exchange.common import RateLimiter

    t = [100.0]
    slept = []

    def sleep(s):
        slept.append(round(s, 6))
        t[0] += s

    lim = RateLimiter(1.05, clock=lambda: t[0], sleep=sleep)
    lim.wait()
    lim.wait()
    t[0] += 0.5
    lim.wait()
    t[0] += 5
    lim.wait()
    assert slept == [1.05, 0.55]


def test_order_detail_and_new_order_limiters_are_applied():
    slept = []
    s = FakeSession()
    s.add("GET", "/api/exchange/orders/49", FakeResponse(200, _order_detail("NEW")))
    ex = make(s, order_detail_interval=1.05, sleep=slept.append)
    ex.get_order("49", "btc_jpy")
    ex.get_order("49", "btc_jpy")
    assert len(slept) == 1 and 0 < slept[0] <= 1.05
