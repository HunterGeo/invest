"""Paper-trading exchange: real public prices, simulated balances and fills.

* Market orders and marketable limit orders fill immediately by walking the live order
  book (up to the limit price for limits). If the book cannot be fetched, they fill at
  ask/bid +- ``fallback_slippage_bps``. The pair's TAKER fee is charged in JPY.
* Non-marketable limit orders rest; on later ``get_order`` / ``open_orders`` calls they
  fill completely at their limit price (MAKER fee) once the ticker has crossed it
  (buy: ask <= limit or last <= limit; sell: bid >= limit or last >= limit).
* ``post_only`` limits that would take liquidity are cancelled (like Coincheck).
* Orders below the pair minimums or not covered by the available balance (total minus
  what resting orders reserve) are rejected with :class:`ExchangeError`.
* ``to_dict()`` / ``from_dict()`` persist balances and orders across restarts.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime, timezone
from typing import Any, Callable

from coinbot.core.types import OrderRequest, OrderResult, Side, Ticker
from coinbot.exchange.base import Exchange, ExchangeError, MarketRules
from coinbot.exchange.common import OrderBook

log = logging.getLogger("coinbot.exchange.paper")

_OPEN = ("open", "partially_filled")
EPS = 1e-12


def _now() -> datetime:
    return datetime.now(timezone.utc)


class PaperExchange(Exchange):
    name = "paper"

    def __init__(
        self,
        balances: dict[str, float] | None = None,
        source: Exchange | None = None,
        *,
        fallback_slippage_bps: float = 5.0,
        use_order_book: bool = True,
        clock: Callable[[], datetime] = _now,
        max_closed_orders: int = 1000,
    ) -> None:
        if source is None:
            from coinbot.exchange.coincheck import CoincheckExchange

            source = CoincheckExchange()  # public endpoints only, no keys
        self.source = source
        self.balances: dict[str, float] = {k.lower(): float(v) for k, v in (balances or {"jpy": 0.0}).items()}
        self.orders: dict[str, dict[str, Any]] = {}
        self._seq = 0
        self.fallback_slippage_bps = fallback_slippage_bps
        self.use_order_book = use_order_book
        self._clock = clock
        self.max_closed_orders = max_closed_orders

    # ------------------------------------------------------------------ market data
    def market_rules(self, symbol: str) -> MarketRules:
        return self.source.market_rules(symbol)

    def get_ticker(self, symbol: str) -> Ticker:
        return self.source.get_ticker(symbol)

    def get_order_book(self, symbol: str) -> OrderBook:
        return self.source.get_order_book(symbol)  # type: ignore[attr-defined]

    def get_candles(self, symbol: str, unit_seconds: int = 3600, limit: int = 300, now=None):
        return self.source.get_candles(symbol, unit_seconds, limit, now=now)  # type: ignore[attr-defined]

    def get_exchange_status(self, symbol: str) -> dict:
        return self.source.get_exchange_status(symbol)  # type: ignore[attr-defined]

    def is_trading_available(self, symbol: str, market_order: bool = False) -> bool:
        return self.source.is_trading_available(symbol, market_order)  # type: ignore[attr-defined]

    # ------------------------------------------------------------------ balances
    def get_balances(self) -> dict[str, float]:
        return {k: v for k, v in self.balances.items() if abs(v) > EPS or k == "jpy"}

    def reserved(self) -> dict[str, float]:
        """Amounts locked by resting orders (JPY incl. worst-case fee for buys)."""
        out: dict[str, float] = {}
        for o in self.orders.values():
            if o["status"] not in _OPEN:
                continue
            base, quote = o["symbol"].split("_")
            left = o["amount"] - o["filled"]
            if o["side"] == "buy":
                out[quote] = out.get(quote, 0.0) + left * o["price"] * (1 + max(o["maker_fee"], o["taker_fee"], 0.0))
            else:
                out[base] = out.get(base, 0.0) + left
        return out

    def available(self, currency: str) -> float:
        return self.balances.get(currency, 0.0) - self.reserved().get(currency, 0.0)

    def available_balances(self) -> dict[str, float]:
        return {c: self.available(c) for c in self.balances}

    # ------------------------------------------------------------------ orders
    def place_order(self, req: OrderRequest) -> OrderResult:
        rules = self.market_rules(req.symbol)
        side = Side(req.side)
        base, quote = req.symbol.split("_")
        if not (req.amount > 0 and math.isfinite(req.amount)):
            raise ExchangeError(f"invalid amount {req.amount!r}")
        amount = rules.round_amount(req.amount)
        if amount + EPS < rules.min_amount:
            raise ExchangeError(f"{req.symbol}: amount {req.amount} below minimum {rules.min_amount}")
        ticker = self.get_ticker(req.symbol)
        limit: float | None = None
        if req.price is not None:
            if not (req.price > 0 and math.isfinite(req.price)):
                raise ExchangeError(f"invalid price {req.price!r}")
            limit = rules.round_price(req.price, side_up=(side == Side.SELL))
        elif req.post_only:
            raise ExchangeError("post_only needs a limit price")
        ref = limit if limit is not None else (ticker.ask if side == Side.BUY else ticker.bid)
        if amount * ref + 1e-9 < rules.min_notional_jpy:
            raise ExchangeError(f"{req.symbol}: order value ¥{amount * ref:.0f} below minimum ¥{rules.min_notional_jpy:.0f}")

        marketable = limit is None or (limit >= ticker.ask if side == Side.BUY else limit <= ticker.bid)
        fills: list[tuple[float, float]] = []
        if marketable:
            fills = self._take(req.symbol, side, amount, limit, ticker)
        taker_qty = sum(q for q, _ in fills)
        taker_cost = sum(q * p for q, p in fills)
        rest = amount - taker_qty if limit is not None else 0.0

        # balance check: the taking part at its actual cost + what the resting part reserves
        if side == Side.BUY:
            need = taker_cost * (1 + max(rules.taker_fee, 0.0))
            if rest > EPS and limit is not None:
                need += rest * limit * (1 + max(rules.maker_fee, rules.taker_fee, 0.0))
            have = self.available(quote)
            if need > have + 1e-6:
                raise ExchangeError(f"insufficient {quote}: need {need:.2f}, available {have:.2f}")
        else:
            have = self.available(base)
            if amount > have + EPS:
                raise ExchangeError(f"insufficient {base}: need {amount}, available {have}")

        self._seq += 1
        oid = f"paper-{self._seq}"
        o: dict[str, Any] = {
            "id": oid,
            "symbol": req.symbol,
            "side": side.value,
            "amount": amount,
            "price": limit,
            "post_only": bool(req.post_only),
            "status": "open",
            "filled": 0.0,
            "cost": 0.0,  # sum(qty * price)
            "fee_jpy": 0.0,
            "maker_fee": rules.maker_fee,
            "taker_fee": rules.taker_fee,
            "created": self._clock().isoformat(),
            "client_tag": req.client_tag,
            "note": "",
        }
        self.orders[oid] = o
        if req.post_only and marketable:
            o["status"] = "cancelled"
            o["note"] = "post_only order would have taken liquidity"
        else:
            for q, p in fills:
                self._apply_fill(o, q, p, rules.taker_fee)
            if limit is None:
                o["status"] = "filled"
            else:
                o["status"] = "filled" if o["amount"] - o["filled"] <= EPS else ("partially_filled" if o["filled"] > EPS else "open")
        log.info("paper order %s %s %s %.8f @ %s -> %s", oid, side.value, req.symbol, amount, limit or "market", o["status"])
        self._prune()
        return self._result(o)

    def get_order(self, order_id: str, symbol: str) -> OrderResult:
        o = self.orders.get(str(order_id))
        if o is None:
            raise ExchangeError(f"unknown paper order {order_id}")
        if o["status"] in _OPEN:
            self._match_resting(o["symbol"])
        return self._result(o)

    def cancel_order(self, order_id: str, symbol: str) -> None:
        o = self.orders.get(str(order_id))
        if o is None:
            raise ExchangeError(f"unknown paper order {order_id}")
        if o["status"] not in _OPEN:
            raise ExchangeError(f"paper order {order_id} is {o['status']}, cannot cancel")
        o["status"] = "cancelled"

    def open_orders(self, symbol: str | None = None) -> list[OrderResult]:
        symbols = {o["symbol"] for o in self.orders.values() if o["status"] in _OPEN and (symbol is None or o["symbol"] == symbol)}
        for s in sorted(symbols):
            self._match_resting(s)
        return [
            self._result(o)
            for o in self.orders.values()
            if o["status"] in _OPEN and (symbol is None or o["symbol"] == symbol)
        ]

    # ------------------------------------------------------------------ matching
    def _take(self, symbol: str, side: Side, amount: float, limit: float | None, ticker: Ticker) -> list[tuple[float, float]]:
        """Immediate fills (qty, price) taking liquidity, up to ``limit`` if given."""
        book: OrderBook | None = None
        if self.use_order_book:
            try:
                book = self.get_order_book(symbol)
            except Exception as e:  # noqa: BLE001 - any source failure -> fallback
                log.warning("paper: order book for %s unavailable (%s); using ticker + slippage", symbol, e)
        slip = self.fallback_slippage_bps / 1e4
        levels = (book.asks if side == Side.BUY else book.bids) if book else []
        fills: list[tuple[float, float]] = []
        left = amount
        if levels:
            for p, q in levels:
                if limit is not None and (p > limit if side == Side.BUY else p < limit):
                    break
                take = min(left, q)
                if take > EPS:
                    fills.append((take, p))
                    left -= take
                if left <= EPS:
                    break
            if left > EPS and limit is None:
                # book exhausted: the rest at the worst level seen, plus slippage
                worst = levels[-1][0]
                fills.append((left, worst * (1 + slip) if side == Side.BUY else worst * (1 - slip)))
        else:
            px = ticker.ask * (1 + slip) if side == Side.BUY else ticker.bid * (1 - slip)
            if limit is not None:
                px = min(px, limit) if side == Side.BUY else max(px, limit)
            fills.append((amount, px))
        return fills

    def _match_resting(self, symbol: str) -> None:
        resting = [o for o in self.orders.values() if o["symbol"] == symbol and o["status"] in _OPEN and o["price"] is not None]
        if not resting:
            return
        try:
            t = self.get_ticker(symbol)
        except ExchangeError as e:
            log.warning("paper: ticker for %s unavailable (%s); resting orders unchanged", symbol, e)
            return
        for o in resting:
            px = o["price"]
            crossed = (t.ask <= px or t.last <= px) if o["side"] == "buy" else (t.bid >= px or t.last >= px)
            if crossed:
                self._apply_fill(o, o["amount"] - o["filled"], px, o["maker_fee"])
                o["status"] = "filled"

    def _apply_fill(self, o: dict, qty: float, price: float, fee_rate: float) -> None:
        if qty <= EPS:
            return
        base, quote = o["symbol"].split("_")
        notional = qty * price
        fee = notional * fee_rate
        if o["side"] == "buy":
            self.balances[quote] = self.balances.get(quote, 0.0) - notional - fee
            self.balances[base] = self.balances.get(base, 0.0) + qty
        else:
            self.balances[base] = self.balances.get(base, 0.0) - qty
            self.balances[quote] = self.balances.get(quote, 0.0) + notional - fee
        o["filled"] += qty
        o["cost"] += notional
        o["fee_jpy"] += fee

    @staticmethod
    def _result(o: dict) -> OrderResult:
        avg = o["cost"] / o["filled"] if o["filled"] > EPS else 0.0
        return OrderResult(
            o["id"], o["symbol"], Side(o["side"]), o["amount"], o["filled"], avg, o["fee_jpy"], o["status"], dict(o)
        )

    def _prune(self) -> None:
        closed = [k for k, o in self.orders.items() if o["status"] not in _OPEN]
        for k in closed[: max(0, len(closed) - self.max_closed_orders)]:
            del self.orders[k]

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        return {"version": 1, "balances": dict(self.balances), "orders": [dict(o) for o in self.orders.values()], "seq": self._seq}

    @classmethod
    def from_dict(cls, d: dict, source: Exchange | None = None, **kwargs: Any) -> "PaperExchange":
        ex = cls(dict(d.get("balances", {})), source, **kwargs)
        ex.orders = {str(o["id"]): dict(o) for o in d.get("orders", [])}
        ex._seq = int(d.get("seq", len(ex.orders)))
        return ex
