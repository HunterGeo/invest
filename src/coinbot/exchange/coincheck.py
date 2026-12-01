"""Coincheck (Japan) spot REST adapter.

Public endpoints (ticker, order book, exchange status, candles) work without keys.
Private endpoints need ``api_key``/``api_secret`` and are signed per Coincheck's scheme:

    ACCESS-KEY       = api_key
    ACCESS-NONCE     = strictly increasing integer (per key)
    ACCESS-SIGNATURE = hex(HMAC-SHA256(secret, f"{nonce}{full_url}{body}"))

``full_url`` includes the query string for GET; ``body`` is the exact JSON string sent
for POST ("" for GET/DELETE).

Safety properties:
* GET/DELETE are retried (re-signed with a fresh nonce) on network errors, HTTP 429 and
  5xx with exponential backoff. A POST (new order) is NEVER retried: if its outcome is
  unknown (timeout, connection drop, 5xx) :class:`OrderStateUnknown` is raised and the
  caller must reconcile with :meth:`CoincheckExchange.find_recent_order` before sending
  anything again.
* Numbers in request bodies are formatted as plain decimal strings using the pair's
  precision (no ``1e-05``, no ``0.30000000000000004``).
* Every private request is logged as ``METHOD path -> status``; keys, nonces and
  signatures are never logged.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import threading
import time
from collections.abc import Mapping
from dataclasses import fields, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Callable
from urllib.parse import urlencode

import pandas as pd
import requests

from coinbot.core.types import OrderRequest, OrderResult, Side, Ticker
from coinbot.data.ohlcv import ohlcv_from_rows
from coinbot.exchange.base import Exchange, ExchangeError, MarketRules, OrderStateUnknown  # noqa: F401 (re-export)
from coinbot.exchange.common import ExecutionFill, OrderBook, RateLimiter, decimals_of, fmt_decimal

log = logging.getLogger("coinbot.exchange.coincheck")

BASE_URL = "https://coincheck.com"
MIN_NOTIONAL_JPY = 500.0
CANDLE_UNITS = (60, 300, 900, 3600, 14400, 43200, 86400)
MAX_CANDLES = 300
MAX_NONCE = 9223372036854775807

# pair -> (min_amount, amount_step, price_tick).
# Minimums/decimals from Coincheck's published table; ticks inferred from live order
# books on 2026-12-01 (pairs marked "inferred" showed few price levels, so the tick
# may in fact be finer — a coarser tick is always valid, just less precise).
_PAIR_TABLE: dict[str, tuple[float, float, float]] = {
    "btc_jpy": (0.001, 1e-8, 1.0),
    "wbtc_jpy": (0.001, 1e-8, 1.0),  # inferred
    "eth_jpy": (0.01, 1e-5, 1.0),
    "sol_jpy": (0.01, 0.01, 1.0),
    "bch_jpy": (0.01, 0.01, 1.0),
    "xrp_jpy": (1.0, 0.01, 0.001),
    "etc_jpy": (1.0, 0.01, 0.01),
    "lsk_jpy": (1.0, 0.01, 0.01),  # inferred
    "bril_jpy": (1.0, 0.01, 0.01),  # inferred
    "mona_jpy": (1.0, 0.01, 0.01),  # inferred
    "trx_jpy": (1.0, 0.01, 0.01),
    "sui_jpy": (1.0, 0.01, 0.001),
    "avax_jpy": (0.1, 0.1, 0.01),
    "fpl_jpy": (100.0, 0.001, 0.001),  # tick inferred
    "fnct_jpy": (100.0, 1.0, 0.001),  # tick inferred
    "chz_jpy": (100.0, 1.0, 0.01),  # tick inferred
    "shib_jpy": (1000.0, 1.0, 0.000001),
    "pepe_jpy": (1000.0, 1.0, 0.000001),
    "xem_jpy": (1.0, 1.0, 0.0001),  # tick inferred
    "iost_jpy": (1.0, 1.0, 0.0001),  # tick inferred
    "imx_jpy": (1.0, 1.0, 0.1),  # tick inferred (book showed 1 decimal only)
    "doge_jpy": (1.0, 1.0, 0.001),
    "mask_jpy": (1.0, 1.0, 0.01),  # tick inferred
    "mana_jpy": (1.0, 1.0, 0.01),  # tick inferred
    "grt_jpy": (1.0, 1.0, 0.01),  # tick inferred
}
# 0.05% maker / 0.10% taker on these bases; 0% on every other pair (2026-12-01).
_FEE_BASES = {"etc", "iost", "fnct", "bril", "fpl"}

_STATUS_MAP = {
    "NEW": "open",
    "WAITING_FOR_TRIGGER": "open",
    "PARTIALLY_FILLED": "partially_filled",
    "FILLED": "filled",
    "CANCELED": "cancelled",
    "CANCELLED": "cancelled",
    "EXPIRED": "cancelled",
    "PARTIALLY_FILLED_CANCELED": "cancelled",
    "PARTIALLY_FILLED_EXPIRED": "cancelled",
}
_TERMINAL = {"filled", "cancelled", "rejected"}
_RETRY_STATUS = {429, 500, 502, 503, 504}


def default_market_rules(symbol: str) -> MarketRules:
    """Static rules for a Coincheck pair (raises ExchangeError for unknown pairs)."""
    try:
        min_amt, step, tick = _PAIR_TABLE[symbol]
    except KeyError:
        raise ExchangeError(f"unknown Coincheck pair {symbol!r}; pass rules_override") from None
    base = symbol.split("_")[0]
    maker, taker = (0.0005, 0.001) if base in _FEE_BASES else (0.0, 0.0)
    return MarketRules(symbol, min_amt, step, tick, MIN_NOTIONAL_JPY, maker, taker)


def known_pairs() -> list[str]:
    return sorted(_PAIR_TABLE)


class NonceGenerator:
    """Strictly increasing nonce (microseconds since epoch, bumped by 1 on collisions)."""

    def __init__(self, clock_us: Callable[[], int] = lambda: time.time_ns() // 1000) -> None:
        self._clock_us = clock_us
        self._last = 0
        self._lock = threading.Lock()

    def next(self) -> int:
        with self._lock:
            n = max(self._last + 1, int(self._clock_us()))
            if n > MAX_NONCE:
                raise ExchangeError("nonce overflow", retryable=False)
            self._last = n
            return n


def sign(secret: str, nonce: int | str, full_url: str, body: str = "") -> str:
    msg = f"{nonce}{full_url}{body}"
    return hmac.new(secret.encode("utf-8"), msg.encode("utf-8"), hashlib.sha256).hexdigest()


def _f(x: Any, default: float = 0.0) -> float:
    if x is None or x == "":
        return default
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if math.isfinite(v) else default


def _parse_time(x: Any) -> datetime | None:
    if x in (None, ""):
        return None
    try:
        if isinstance(x, (int, float)):
            return datetime.fromtimestamp(float(x), tz=timezone.utc)
        t = pd.Timestamp(x)
        t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
        return t.to_pydatetime()
    except (ValueError, TypeError):
        return None


def _utc(t: datetime | pd.Timestamp | str | None) -> pd.Timestamp:
    if t is None:
        return pd.Timestamp.now(tz="UTC")
    ts = pd.Timestamp(t)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _side_of(order_type: str | None) -> Side:
    return Side.BUY if str(order_type or "").lower() in ("buy", "market_buy") else Side.SELL


class CoincheckExchange(Exchange):
    name = "coincheck"

    def __init__(
        self,
        api_key: str | None = None,
        api_secret: str | None = None,
        session: requests.Session | None = None,
        rules_override: Mapping[str, MarketRules | Mapping[str, Any]] | None = None,
        *,
        base_url: str = BASE_URL,
        timeout: float = 10.0,
        max_retries: int = 3,
        backoff: float = 0.5,
        sleep: Callable[[float], None] = time.sleep,
        nonce: NonceGenerator | None = None,
        public_interval: float = 0.5,
        private_interval: float = 0.25,
        order_interval: float = 0.35,  # new orders: limit is 4/s across pairs
        order_detail_interval: float = 1.05,  # order detail: limit is 1/s
        fills_max_pages: int = 5,
        fill_settle_delay: float = 1.0,
    ) -> None:
        self._key = api_key or None
        self._secret = api_secret or None
        self.session = session if session is not None else requests.Session()
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff = backoff
        self._sleep = sleep
        self._nonce = nonce or NonceGenerator()
        self._public_limiter = RateLimiter(public_interval, sleep=sleep)
        self._private_limiter = RateLimiter(private_interval, sleep=sleep)
        self._endpoint_limiters = {
            "order_new": RateLimiter(order_interval, sleep=sleep),
            "order_detail": RateLimiter(order_detail_interval, sleep=sleep),
        }
        self.fills_max_pages = fills_max_pages
        self.fill_settle_delay = fill_settle_delay
        self._rules_override = dict(rules_override or {})
        self._fees: dict[str, tuple[float, float]] = {}  # pair -> (maker, taker) fractions
        # order_id -> {"symbol", "side", "amount", "created"} for orders placed by us
        self._placed: dict[str, dict] = {}

    def __repr__(self) -> str:  # never show secrets
        return f"CoincheckExchange(keys={'set' if self.has_keys else 'missing'}, base_url={self.base_url!r})"

    @property
    def has_keys(self) -> bool:
        return bool(self._key and self._secret)

    # ================================================================== http
    def _require_keys(self) -> None:
        if not self.has_keys:
            raise ExchangeError(
                "Coincheck API key/secret missing: private endpoints need COINCHECK_API_KEY and "
                "COINCHECK_API_SECRET",
                retryable=False,
            )

    def _request(
        self,
        method: str,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        body: Mapping[str, Any] | None = None,
        private: bool = False,
        limiter: str | None = None,
    ) -> Any:
        method = method.upper()
        if private:
            self._require_keys()
        url = f"{self.base_url}{path}"
        if params:
            q = urlencode([(k, v) for k, v in params.items() if v is not None])
            full_url = f"{url}?{q}" if q else url
        else:
            full_url = url
        body_str = json.dumps(dict(body), separators=(",", ":")) if body is not None else ""
        is_order_post = method == "POST"
        attempts = 1 if is_order_post else 1 + max(0, self.max_retries)
        last: str = ""
        for attempt in range(attempts):
            if private:
                self._private_limiter.wait()
            else:
                self._public_limiter.wait()
            if limiter:
                self._endpoint_limiters[limiter].wait()
            headers = {"Accept": "application/json", "User-Agent": "coinbot/0.1"}
            if body is not None:
                headers["Content-Type"] = "application/json"
            if private:
                nonce = self._nonce.next()
                headers["ACCESS-KEY"] = self._key  # type: ignore[assignment]
                headers["ACCESS-NONCE"] = str(nonce)
                headers["ACCESS-SIGNATURE"] = sign(self._secret, nonce, full_url, body_str)  # type: ignore[arg-type]
            try:
                resp = self.session.request(
                    method,
                    full_url,
                    headers=headers,
                    data=body_str.encode("utf-8") if body is not None else None,
                    timeout=self.timeout,
                )
            except requests.RequestException as e:  # timeouts, resets, broken chunked reads, ...
                if private:
                    log.info("coincheck %s %s -> network error %s", method, path, type(e).__name__)
                if is_order_post:
                    raise OrderStateUnknown(
                        f"POST {path} outcome unknown ({type(e).__name__}); the order may have been "
                        "placed — reconcile with find_recent_order() before retrying"
                    ) from e
                last = f"{type(e).__name__}: {e}"
                if attempt < attempts - 1:
                    self._sleep(self.backoff * (2**attempt))
                    continue
                raise ExchangeError(f"{method} {path} failed: {last}", retryable=True) from e

            status = int(resp.status_code)
            if private:
                log.info("coincheck %s %s -> %s", method, path, status)
            if status in _RETRY_STATUS:
                if status == 429:
                    (self._private_limiter if private else self._public_limiter).penalize(1.0)
                if is_order_post:
                    if status == 429:
                        raise ExchangeError(f"POST {path} rate limited (429); order not accepted", retryable=True)
                    raise OrderStateUnknown(
                        f"POST {path} returned HTTP {status}; the order may have been placed — "
                        "reconcile with find_recent_order() before retrying",
                        payload=_json_or_none(resp),
                    )
                last = f"HTTP {status}"
                if attempt < attempts - 1:
                    ra = _f(getattr(resp, "headers", {}).get("Retry-After"), 0.0) if getattr(resp, "headers", None) else 0.0
                    self._sleep(max(ra, self.backoff * (2**attempt)))
                    continue
                raise ExchangeError(f"{method} {path} failed: {last}", retryable=True, payload=_json_or_none(resp))

            payload = _safe_json(resp)
            if status == 401:
                raise ExchangeError(
                    f"{method} {path}: authentication failed (401) — check key, permissions, nonce, clock",
                    retryable=False,
                    payload=None if payload is _NO_JSON else payload,
                )
            if payload is _NO_JSON:
                if is_order_post:  # e.g. an HTML error page from a proxy: cannot tell what happened
                    raise OrderStateUnknown(
                        f"POST {path}: non-JSON response (HTTP {status}); the order may have been placed — "
                        "reconcile with find_recent_order() before retrying"
                    )
                raise ExchangeError(f"{method} {path}: non-JSON response (HTTP {status})", retryable=status >= 500)
            if status >= 400 or (isinstance(payload, dict) and payload.get("success") is False):
                err = payload.get("error") if isinstance(payload, dict) else payload
                raise ExchangeError(f"{method} {path} rejected (HTTP {status}): {err}", retryable=False, payload=payload)
            return payload
        raise ExchangeError(f"{method} {path} failed: {last}", retryable=True)  # pragma: no cover

    # ================================================================== rules / fees
    def market_rules(self, symbol: str) -> MarketRules:
        ov = self._rules_override.get(symbol)
        if isinstance(ov, MarketRules):
            return ov
        try:
            rules = default_market_rules(symbol)
        except ExchangeError:
            if isinstance(ov, Mapping) and {"min_amount", "amount_step", "price_tick"} <= set(ov):
                return MarketRules(symbol=symbol, **{k: v for k, v in ov.items() if k != "symbol"})
            raise
        if symbol in self._fees:
            mk, tk = self._fees[symbol]
            rules = replace(rules, maker_fee=mk, taker_fee=tk)
        if isinstance(ov, Mapping):
            allowed = {f.name for f in fields(MarketRules)} - {"symbol"}
            rules = replace(rules, **{k: v for k, v in ov.items() if k in allowed})
        return rules

    def fetch_trading_fees(self) -> dict[str, dict[str, float]]:
        """Account fee rates per pair as FRACTIONS (Coincheck reports percent strings).
        Cached and used by :meth:`market_rules` afterwards."""
        d = self._request("GET", "/api/accounts", private=True)
        out: dict[str, dict[str, float]] = {}
        for pair, f in (d.get("exchange_fees") or {}).items():
            if not isinstance(f, Mapping):
                continue
            mk = _f(f.get("maker_fee_rate"), math.nan) / 100.0
            tk = _f(f.get("taker_fee_rate"), math.nan) / 100.0
            if math.isfinite(mk) and math.isfinite(tk):
                out[pair] = {"maker": mk, "taker": tk}
                self._fees[pair] = (mk, tk)
        return out

    # ================================================================== public market data
    def get_ticker(self, symbol: str) -> Ticker:
        d = self._request("GET", "/api/ticker", params={"pair": symbol})
        bid, ask, last = _f(d.get("bid")), _f(d.get("ask")), _f(d.get("last"))
        if bid <= 0 or ask <= 0:
            raise ExchangeError(f"{symbol}: bad ticker {d}", retryable=True, payload=d)
        t = _parse_time(d.get("timestamp")) or datetime.now(timezone.utc)
        return Ticker(symbol, last if last > 0 else (bid + ask) / 2, bid, ask, t)

    def get_order_book(self, symbol: str) -> OrderBook:
        d = self._request("GET", "/api/order_books", params={"pair": symbol})
        asks = sorted(((_f(p), _f(a)) for p, a in d.get("asks", [])), key=lambda x: x[0])
        bids = sorted(((_f(p), _f(a)) for p, a in d.get("bids", [])), key=lambda x: -x[0])
        return OrderBook(symbol, [x for x in asks if x[1] > 0], [x for x in bids if x[1] > 0], datetime.now(timezone.utc))

    def get_exchange_status(self, symbol: str) -> dict:
        """``{"pair", "status": "available"|"itayose"|"stop", "timestamp", "availability":
        {"order", "market_order", "cancel"}}`` for ``symbol``."""
        d = self._request("GET", "/api/exchange_status", params={"pair": symbol})
        for row in d.get("exchange_status", []) or []:
            if row.get("pair") == symbol:
                return row
        raise ExchangeError(f"{symbol}: not in exchange_status response", payload=d)

    def is_trading_available(self, symbol: str, market_order: bool = False) -> bool:
        st = self.get_exchange_status(symbol)
        av = st.get("availability") or {}
        ok = st.get("status") == "available" and bool(av.get("order", False))
        return ok and (bool(av.get("market_order", False)) if market_order else True)

    def get_candles(
        self,
        symbol: str,
        unit_seconds: int = 3600,
        limit: int = MAX_CANDLES,
        now: datetime | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        """CLOSED candles only (``time + unit <= now``), ascending, UTC bar-open index.

        Uses the undocumented chart endpoint: newest first, row 0 is the still-forming
        bar (dropped here), at most 300 bars, no paging back."""
        if unit_seconds not in CANDLE_UNITS:
            raise ValueError(f"unit_seconds must be one of {CANDLE_UNITS}")
        limit = max(1, min(int(limit), MAX_CANDLES))
        rows = self._request(
            "GET",
            "/api/charts/candle_rates",
            params={"pair": symbol, "unit": unit_seconds, "limit": limit, "market": "coincheck", "v2": "true"},
        )
        if not isinstance(rows, list):
            raise ExchangeError(f"{symbol}: unexpected candle payload {str(rows)[:200]}", retryable=True)
        df = ohlcv_from_rows([(r[0], r[1], r[2], r[3], r[4], r[5]) for r in rows if len(r) >= 6], time_unit="s")
        cutoff = _utc(now)
        return df[df.index + pd.Timedelta(seconds=unit_seconds) <= cutoff].tail(limit)

    # ================================================================== account
    def get_balance_breakdown(self) -> dict[str, dict[str, float]]:
        """``{currency: {"available": x, "reserved": y}}`` from /api/accounts/balance."""
        d = self._request("GET", "/api/accounts/balance", private=True)
        out: dict[str, dict[str, float]] = {}
        for k, v in d.items():
            if k == "success" or "_" in k:
                continue
            out[k.lower()] = {"available": _f(v), "reserved": _f(d.get(f"{k}_reserved"))}
        return out

    def get_balances(self) -> dict[str, float]:
        return {c: b["available"] + b["reserved"] for c, b in self.get_balance_breakdown().items()}

    def available_balances(self) -> dict[str, float]:
        return {c: b["available"] for c, b in self.get_balance_breakdown().items()}

    # ================================================================== orders
    def build_order_body(self, req: OrderRequest, ticker: Ticker | None = None) -> dict[str, str]:
        """Validate/round ``req`` and build the POST body (all numbers as strings).
        ``ticker`` is needed for market orders (fetched if not given)."""
        rules = self.market_rules(req.symbol)
        side = Side(req.side)
        adec, pdec = decimals_of(rules.amount_step), decimals_of(rules.price_tick)
        if not (req.amount > 0 and math.isfinite(req.amount)):
            raise ExchangeError(f"invalid amount {req.amount!r}")
        amount = rules.round_amount(req.amount)
        if amount + 1e-12 < rules.min_amount:
            raise ExchangeError(f"{req.symbol}: amount {req.amount} below minimum {rules.min_amount}")
        body: dict[str, str] = {"pair": req.symbol}
        if req.price is not None:
            if not (req.price > 0 and math.isfinite(req.price)):
                raise ExchangeError(f"invalid price {req.price!r}")
            rate = rules.round_price(req.price, side_up=(side == Side.SELL))
            if not rules.is_tradable(amount, rate):
                raise ExchangeError(f"{req.symbol}: {amount} @ {rate} below minimum order value ¥{rules.min_notional_jpy:.0f}")
            body["order_type"] = side.value
            body["rate"] = fmt_decimal(rate, pdec)
            body["amount"] = fmt_decimal(amount, adec, round_down=True)
            if req.post_only:
                body["time_in_force"] = "post_only"
            return body
        if req.post_only:
            raise ExchangeError("post_only needs a limit price (market orders always take)")
        ticker = ticker or self.get_ticker(req.symbol)
        if side == Side.SELL:
            if not rules.is_tradable(amount, ticker.bid):
                raise ExchangeError(f"{req.symbol}: market sell {amount} below minimum order value")
            body["order_type"] = "market_sell"
            body["amount"] = fmt_decimal(amount, adec, round_down=True)
        else:
            jpy = math.floor(amount * ticker.ask + 1e-9)
            if jpy + 1e-9 < rules.min_notional_jpy:
                raise ExchangeError(f"{req.symbol}: market buy ¥{jpy} below minimum order value")
            body["order_type"] = "market_buy"
            body["market_buy_amount"] = str(int(jpy))
        return body

    def place_order(self, req: OrderRequest) -> OrderResult:
        self._require_keys()
        body = self.build_order_body(req)
        amount = self.market_rules(req.symbol).round_amount(req.amount)
        sent_at = datetime.now(timezone.utc)
        resp = self._request("POST", "/api/exchange/orders", body=body, private=True, limiter="order_new")
        if not isinstance(resp, dict) or resp.get("id") is None:
            raise OrderStateUnknown(f"order response without id: {resp}", payload=resp)
        oid = str(resp["id"])
        self._placed[oid] = {"symbol": req.symbol, "side": Side(req.side), "amount": amount, "created": sent_at}
        log.info("coincheck order %s placed: %s", oid, {k: v for k, v in body.items()})
        return OrderResult(oid, req.symbol, Side(req.side), amount, status="open", raw=resp)

    def cancel_order(self, order_id: str, symbol: str) -> None:
        self._request("DELETE", f"/api/exchange/orders/{order_id}", private=True)

    def get_order(self, order_id: str, symbol: str) -> OrderResult:
        d = self._request("GET", f"/api/exchange/orders/{order_id}", private=True, limiter="order_detail")
        o = d.get("order", d) if isinstance(d, dict) else {}
        raw_status = str(o.get("status", "")).upper()
        status = _STATUS_MAP.get(raw_status)
        if status is None:
            log.warning("coincheck order %s: unknown status %r, treating as open", order_id, raw_status)
            status = "open"
        placed = self._placed.get(str(order_id), {})
        symbol = o.get("pair") or symbol
        side = _side_of(o.get("order_type")) if o.get("order_type") else placed.get("side", Side.BUY)
        executed = _f(o.get("executed_amount"), math.nan)
        created = _parse_time(o.get("created_at")) or placed.get("created")
        since = created - timedelta(minutes=2) if created else None

        fills: list[ExecutionFill] = []
        need_fills = executed > 0 if math.isfinite(executed) else status != "open"
        if need_fills:
            fills = self.get_fills(order_id=str(order_id), since=since)
            f_amt = sum(f.amount for f in fills)
            if status in _TERMINAL and math.isfinite(executed) and executed > f_amt * (1 + 1e-9) + 1e-12 and self.fill_settle_delay > 0:
                self._sleep(self.fill_settle_delay)  # transactions list can lag the order state
                fills = self.get_fills(order_id=str(order_id), since=since)

        raw = dict(o)
        f_amt = sum(f.amount for f in fills)
        if f_amt > 0:
            avg = sum(f.amount * f.price for f in fills) / f_amt
            fee = sum(f.fee_jpy for f in fills)
            filled = f_amt
            if math.isfinite(executed) and executed > f_amt * (1 + 1e-9) + 1e-12:
                fee *= executed / f_amt
                filled = executed
                raw["fills_incomplete"] = True
        elif math.isfinite(executed) and executed > 0:
            filled = executed
            emba = _f(o.get("executed_market_buy_amount"))
            avg = emba / executed if emba > 0 else _f(o.get("rate"))
            # the order's own *_fee_rate fields have undocumented units -> use our rules
            fee = filled * avg * max(self.market_rules(symbol).taker_fee, 0.0)
            raw["fee_estimated"] = True
        else:
            filled, avg, fee = 0.0, 0.0, 0.0

        req_amt = _f(o.get("amount"), 0.0) or placed.get("amount", 0.0)
        if req_amt <= 0:
            mba = _f(o.get("market_buy_amount"))
            req_amt = mba / avg if mba > 0 and avg > 0 else filled
        raw["fills"] = [f.raw for f in fills]
        return OrderResult(str(order_id), symbol, side, req_amt, filled, avg, fee, status, raw)

    def open_orders(self, symbol: str | None = None) -> list[OrderResult]:
        """Open orders. ``requested_amount`` is the original amount when the order was
        placed by this instance, else the PENDING amount (all Coincheck reports)."""
        d = self._request("GET", "/api/exchange/orders/opens", private=True)
        out: list[OrderResult] = []
        for o in d.get("orders", []) or []:
            if symbol and o.get("pair") != symbol:
                continue
            oid = str(o.get("id"))
            pending = _f(o.get("pending_amount"))
            placed = self._placed.get(oid)
            if placed and placed["amount"] > 0:
                req_amt = placed["amount"]
                filled = max(0.0, req_amt - pending) if pending > 0 else 0.0
            else:
                req_amt, filled = pending, 0.0
            status = "partially_filled" if filled > 1e-12 else "open"
            out.append(OrderResult(oid, o.get("pair", symbol or ""), _side_of(o.get("order_type")), req_amt, filled, 0.0, 0.0, status, dict(o)))
        return out

    # ================================================================== fills
    @staticmethod
    def parse_fill(row: Mapping[str, Any]) -> ExecutionFill:
        pair = str(row.get("pair", ""))
        base, _, quote = pair.partition("_")
        funds = row.get("funds") or {}
        base_amt = _f(funds.get(base))
        price = _f(row.get("rate"))
        fee = _f(row.get("fee"))
        fee_cur = str(row.get("fee_currency") or quote or "jpy").lower()
        if fee_cur in (quote, "jpy"):
            fee_jpy = fee
        elif fee_cur == base:
            fee_jpy = fee * price
        else:
            log.warning("fill %s: fee in unexpected currency %s; not converted", row.get("id"), fee_cur)
            fee_jpy = 0.0
        side = str(row.get("side") or ("buy" if base_amt > 0 else "sell")).lower()
        return ExecutionFill(
            id=str(row.get("id")),
            order_id=str(row.get("order_id")),
            time=_parse_time(row.get("created_at")),
            symbol=pair,
            side=side,
            amount=abs(base_amt),
            price=price,
            fee=fee,
            fee_currency=fee_cur,
            fee_jpy=fee_jpy,
            liquidity=str(row.get("liquidity") or ""),
            raw=dict(row),
        )

    def get_fills(
        self,
        order_id: str | None = None,
        limit: int = 100,
        since: datetime | None = None,
        max_pages: int | None = None,
    ) -> list[ExecutionFill]:
        """Recent executions, newest first (``transactions_pagination``).

        With ``order_id``: all fills of that order found within ``max_pages`` pages
        (stops early once rows are older than ``since``). Without: up to ``limit``
        most recent fills (optionally only those at/after ``since``)."""
        page_limit = 100
        max_pages = max_pages or (self.fills_max_pages if order_id else max(1, math.ceil(limit / page_limit)))
        out: list[ExecutionFill] = []
        starting_after: str | None = None
        for _ in range(max_pages):
            params: dict[str, Any] = {"limit": page_limit, "order": "desc"}
            if starting_after is not None:
                params["starting_after"] = starting_after
            d = self._request("GET", "/api/exchange/orders/transactions_pagination", params=params, private=True)
            rows = d.get("data", []) or []
            oldest: datetime | None = None
            for row in rows:
                f = self.parse_fill(row)
                oldest = f.time or oldest
                if order_id is not None and f.order_id != str(order_id):
                    continue
                if since is not None and f.time is not None and f.time < since:
                    continue
                out.append(f)
            if len(rows) < page_limit:
                break
            if order_id is None and len(out) >= limit:
                break
            if since is not None and oldest is not None and oldest < since:
                break
            starting_after = str(rows[-1].get("id"))
        return out if order_id is not None else out[:limit]

    # ================================================================== reconciliation
    def find_recent_order(
        self,
        symbol: str,
        side: Side | str,
        amount: float,
        since: datetime,
        *,
        rel_tol: float = 0.02,
        exclude_ids: set[str] | None = None,
        clock_skew: timedelta = timedelta(seconds=10),
    ) -> OrderResult | None:
        """After :class:`OrderStateUnknown`, look for an order matching (symbol, side,
        size <= amount*(1+rel_tol)) created at/after ``since``: first among open orders,
        then among recent fills. Returns its current :meth:`get_order` state, or None
        if nothing matches (then it is safe to resend). Orders this instance already
        knows (returned by ``place_order``) and ``exclude_ids`` are ignored."""
        side = Side(side)
        since_dt = _utc(since).to_pydatetime() - clock_skew
        skip = set(exclude_ids or ()) | set(self._placed)
        cap = amount * (1 + rel_tol) + 1e-12
        cands: list[tuple[datetime, str]] = []
        for o in self.open_orders(symbol):
            if o.order_id in skip or o.side != side:
                continue
            created = _parse_time(o.raw.get("created_at"))
            if created is not None and created < since_dt:
                continue
            if _f(o.raw.get("pending_amount"), o.requested_amount) <= cap or o.raw.get("pending_market_buy_amount"):
                cands.append((created or datetime.now(timezone.utc), o.order_id))
        if not cands:
            by_order: dict[str, list[ExecutionFill]] = {}
            for f in self.get_fills(limit=100, since=since_dt):
                if f.symbol == symbol and f.side == side.value and f.order_id not in skip:
                    by_order.setdefault(f.order_id, []).append(f)
            for oid, fs in by_order.items():
                if sum(f.amount for f in fs) <= cap:
                    t = min((f.time for f in fs if f.time), default=datetime.now(timezone.utc))
                    cands.append((t, oid))
        if not cands:
            return None
        _, oid = max(cands)
        log.warning("reconcile: found order %s matching %s %s %.8f since %s", oid, side.value, symbol, amount, since)
        return self.get_order(oid, symbol)


_NO_JSON = object()


def _safe_json(resp: Any) -> Any:
    try:
        return resp.json()
    except ValueError:
        return _NO_JSON
    except Exception:  # pragma: no cover - fake sessions
        return _NO_JSON


def _json_or_none(resp: Any) -> Any:
    p = _safe_json(resp)
    return None if p is _NO_JSON else p
