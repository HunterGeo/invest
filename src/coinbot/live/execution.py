"""Order netting + execution for the live/paper runner.

Every sleeve produces its own pending orders (signed base quantities). Per symbol we:

1. clamp each sleeve's sell to what it holds and each buy to the cash it has;
2. cross buys against sells *internally* (one sleeve sells to another at the touch mid,
   or at the real fill price when an exchange order is also sent) — zero fees, zero
   slippage, no exchange order needed for that part;
3. send ONE exchange order for the net remainder (if it meets exchange minimums), wait
   up to ``order_timeout_seconds`` for it to fill, cancel any rest;
4. split the real fill (amount and fee) pro-rata across the sleeves on the net side.

Whatever could not be filled (exchange minimum, partial fill, clamped by the per-order
cap) stays pending and is retried on the next poll, until the sleeve's next bar replaces
it. That keeps live behaviour close to the backtest, which assumes the order fills at
the next bar open.
"""

from __future__ import annotations

import logging
import math
import time as _time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Callable

from coinbot.config import ExecutionConfig, RiskConfig
from coinbot.core.types import Fill, OrderRequest, OrderResult, Side, Ticker
from coinbot.exchange.base import Exchange, ExchangeError, MarketRules, OrderStateUnknown
from coinbot.portfolio.sleeve import Sleeve

log = logging.getLogger("coinbot.execution")

DUST = 1e-10


@dataclass
class PendingOrder:
    sleeve_id: str
    symbol: str
    qty: float  # signed base units: + buy, - sell
    reason: str = "signal"  # signal | stop | risk
    created: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict:
        return {"sleeve_id": self.sleeve_id, "symbol": self.symbol, "qty": self.qty, "reason": self.reason, "created": self.created}

    @classmethod
    def from_dict(cls, d: dict) -> "PendingOrder":
        return cls(**d)


@dataclass
class ExecutionReport:
    fills: list[Fill]
    remaining: list[PendingOrder]
    exchange_orders: list[OrderResult]
    notes: list[str]


class NettingExecutor:
    def __init__(
        self,
        exchange: Exchange,
        exec_cfg: ExecutionConfig,
        risk_cfg: RiskConfig,
        sleep: Callable[[float], None] = _time.sleep,
        clock: Callable[[], float] = _time.monotonic,
    ) -> None:
        self.ex = exchange
        self.cfg = exec_cfg
        self.risk = risk_cfg
        self._sleep = sleep
        self._clock = clock
        # symbol -> uncertain order we must find before sending anything else for it
        self._unknown: dict[str, dict] = {}
        self.unknown_min_checks = 3
        self.unknown_min_seconds = 90.0

    # ------------------------------------------------------------------ public
    def execute(self, pending: list[PendingOrder], sleeves: dict[str, Sleeve], now: datetime) -> ExecutionReport:
        fills: list[Fill] = []
        remaining: list[PendingOrder] = []
        orders: list[OrderResult] = []
        notes: list[str] = []
        by_symbol: dict[str, list[PendingOrder]] = {}
        for p in pending:
            if abs(p.qty) > DUST and p.sleeve_id in sleeves:
                by_symbol.setdefault(p.symbol, []).append(p)
        for symbol, plist in sorted(by_symbol.items()):
            if symbol in self._unknown:
                f0, plist, blocked, n0 = self._resolve_unknown(symbol, plist, sleeves, now)
                fills += f0
                notes += n0
                if blocked:
                    remaining += plist
                    continue
                plist = [p for p in plist if abs(p.qty) > DUST]
                if not plist:
                    continue
            try:
                f, r, o, n = self._execute_symbol(symbol, plist, sleeves, now)
            except ExchangeError as e:
                log.error("execution failed for %s: %s", symbol, e)
                f, r, o, n = [], plist, [], [f"{symbol}: exchange error {e}"]
            fills += f
            remaining += r
            orders += o
            notes += n
        return ExecutionReport(fills, remaining, orders, notes)

    # ------------------------------------------------------------------ per symbol
    def _execute_symbol(
        self, symbol: str, plist: list[PendingOrder], sleeves: dict[str, Sleeve], now: datetime
    ) -> tuple[list[Fill], list[PendingOrder], list[OrderResult], list[str]]:
        notes: list[str] = []
        ticker = self.ex.get_ticker(symbol)
        rules = self.ex.market_rules(symbol)
        fee_rate = max(rules.taker_fee, 0.0)
        ref_buy = ticker.ask * (1 + self.cfg.limit_offset_bps / 1e4)

        # 1) clamp requests to what each sleeve can actually do right now
        req: dict[str, float] = {}  # sleeve_id -> signed qty
        reason: dict[str, str] = {}
        for p in plist:
            sl = sleeves[p.sleeve_id]
            q = req.get(p.sleeve_id, 0.0) + p.qty
            req[p.sleeve_id] = q
            # stops/risk exits dominate the reason label
            if p.reason != "signal" or p.sleeve_id not in reason:
                reason[p.sleeve_id] = p.reason
        for sid in list(req):
            sl = sleeves[sid]
            q = req[sid]
            if q < 0:
                q = -min(-q, sl.qty(symbol))
            elif q > 0:
                q = min(q, max(0.0, sl.cash) / (ref_buy * (1 + fee_rate)))
            if abs(q) <= DUST:
                del req[sid]
            else:
                req[sid] = q
        if not req:
            return [], [], [], notes

        buys = {s: q for s, q in req.items() if q > 0}
        sells = {s: -q for s, q in req.items() if q < 0}
        tb, ts = sum(buys.values()), sum(sells.values())
        cross = min(tb, ts)
        net = tb - ts  # >0 net buy, <0 net sell

        # 2) real order for the net remainder
        order: OrderResult | None = None
        filled, avg_px, fee_jpy = 0.0, 0.0, 0.0
        if abs(net) > DUST:
            side = Side.BUY if net > 0 else Side.SELL
            amount = rules.round_amount(abs(net))
            px_ref = ticker.ask if side == Side.BUY else ticker.bid
            cap = self.risk.max_order_jpy / max(px_ref, 1e-9)
            if amount > cap:
                notes.append(f"{symbol}: order {amount:.8f} clamped to max_order_jpy ({cap:.8f})")
                amount = rules.round_amount(cap)
            if rules.is_tradable(amount, px_ref):
                self._check_balance(symbol, side, amount, px_ref, fee_rate)
                sent_at = datetime.now(timezone.utc)
                try:
                    order = self._send_and_wait(symbol, side, amount, ticker, rules)
                except OrderStateUnknown:
                    # the order may exist: remember who asked for it and never resend blindly
                    self._unknown[symbol] = {
                        "side": side, "amount": amount, "since": sent_at, "checks": 0,
                        "t0": self._clock(), "requests": dict(buys if side == Side.BUY else sells),
                    }
                    log.error("%s: order state unknown after send; will look for it before any new order", symbol)
                    raise
                filled, avg_px, fee_jpy = order.filled_amount, order.avg_price, order.fee_jpy
            else:
                notes.append(
                    f"{symbol}: net {side.value} {amount:.8f} below exchange minimum "
                    f"({rules.min_amount} / ¥{rules.min_notional_jpy:.0f}); kept pending"
                )
        cross_px = avg_px if filled > DUST else ticker.mid

        # 3) allocate
        alloc: dict[str, tuple[float, float, float]] = {}  # sid -> (qty, price, fee)
        if net >= 0:
            for s, q in sells.items():  # sells fully crossed internally
                alloc[s] = (q, cross_px, 0.0)
            got = cross + filled
            for s, q in buys.items():
                share = q / tb if tb > 0 else 0.0
                qx = got * share
                # blend price: internal part at cross_px, exchange part at avg_px
                part_x = cross * share
                part_e = filled * share
                price = (part_x * cross_px + part_e * (avg_px or cross_px)) / qx if qx > DUST else cross_px
                alloc[s] = (qx, price, fee_jpy * share)
        else:
            for s, q in buys.items():
                alloc[s] = (q, cross_px, 0.0)
            got = cross + filled
            for s, q in sells.items():
                share = q / ts if ts > 0 else 0.0
                qx = got * share
                part_x = cross * share
                part_e = filled * share
                price = (part_x * cross_px + part_e * (avg_px or cross_px)) / qx if qx > DUST else cross_px
                alloc[s] = (qx, price, fee_jpy * share)

        fills: list[Fill] = []
        remaining: list[PendingOrder] = []
        for sid, q_req in req.items():
            qx, price, fee = alloc.get(sid, (0.0, 0.0, 0.0))
            side = Side.BUY if q_req > 0 else Side.SELL
            if qx > DUST:
                sleeves[sid].apply_fill(symbol, side, qx, price, fee)
                fills.append(Fill(now, sid, symbol, side, qx, price, fee, reason.get(sid, "signal")))
            left = abs(q_req) - qx
            if left > max(DUST, abs(q_req) * 1e-6):
                remaining.append(PendingOrder(sid, symbol, left if q_req > 0 else -left, reason.get(sid, "signal")))
        return fills, remaining, ([order] if order else []), notes


    def _resolve_unknown(
        self, symbol: str, plist: list[PendingOrder], sleeves: dict[str, Sleeve], now: datetime
    ) -> tuple[list[Fill], list[PendingOrder], bool, list[str]]:
        """Find an order whose send was uncertain. Returns (fills, pending, blocked, notes).

        - found: wait for it to finish, book its fills pro-rata to the sleeves that asked
          for it, and reduce their pending orders by what was filled;
        - not found yet: keep the symbol blocked (no new orders) until it has been checked
          ``unknown_min_checks`` times over at least ``unknown_min_seconds``;
        - never found: it did not reach the exchange, so trading resumes normally.
        """
        u = self._unknown[symbol]
        try:
            found = self.ex.find_recent_order(symbol, u["side"], u["amount"], u["since"])
        except ExchangeError as e:
            return [], plist, True, [f"{symbol}: checking uncertain order failed: {e}"]
        if found is None:
            u["checks"] += 1
            if u["checks"] < self.unknown_min_checks or self._clock() - u["t0"] < self.unknown_min_seconds:
                return [], plist, True, [f"{symbol}: uncertain order not found yet (check {u['checks']}); not resending"]
            del self._unknown[symbol]
            return [], plist, False, [f"{symbol}: uncertain order never reached the exchange; resuming"]
        res = self._wait_terminal(found, symbol, u["side"], u["amount"])
        del self._unknown[symbol]
        fills: list[Fill] = []
        reqs = u["requests"]
        total = sum(reqs.values())
        side = u["side"]
        sign = 1.0 if side == Side.BUY else -1.0
        filled = res.filled_amount
        for sid, q in reqs.items():
            share = q / total if total > 0 else 0.0
            qx = filled * share
            if qx <= DUST or sid not in sleeves:
                continue
            sleeves[sid].apply_fill(symbol, side, qx, res.avg_price, res.fee_jpy * share)
            fills.append(Fill(now, sid, symbol, side, qx, res.avg_price, res.fee_jpy * share, "signal"))
            left = qx  # reduce that sleeve's same-direction pending orders
            for p in plist:
                if left <= DUST:
                    break
                if p.sleeve_id == sid and p.qty * sign > 0:
                    take = min(abs(p.qty), left)
                    p.qty -= sign * take
                    left -= take
        note = f"{symbol}: recovered uncertain order {res.order_id}: filled {filled:.8f} @ {res.avg_price:,.2f}"
        log.warning(note)
        return fills, plist, False, [note]

    # ------------------------------------------------------------------ helpers
    def _check_balance(self, symbol: str, side: Side, amount: float, px: float, fee_rate: float) -> None:
        """Refuse to send an order the real account cannot cover (state drift guard)."""
        base, quote = symbol.split("_")
        bal = self.ex.available_balances()
        if side == Side.BUY:
            need = amount * px * (1 + fee_rate + self.cfg.limit_offset_bps / 1e4)
            if bal.get(quote, 0.0) + 1e-6 < need:
                raise ExchangeError(f"insufficient {quote}: need {need:.0f}, have {bal.get(quote, 0.0):.0f}")
        else:
            if bal.get(base, 0.0) + 1e-12 < amount:
                raise ExchangeError(f"insufficient {base}: need {amount}, have {bal.get(base, 0.0)}")

    def _send_and_wait(self, symbol: str, side: Side, amount: float, ticker: Ticker, rules: MarketRules) -> OrderResult:
        if self.cfg.order_type == "market":
            req = OrderRequest(symbol, side, amount, None, client_tag="coinbot")
        else:
            off = self.cfg.limit_offset_bps / 1e4
            if side == Side.BUY:
                price = rules.round_price(ticker.ask * (1 + off), side_up=True)
            else:
                price = rules.round_price(ticker.bid * (1 - off), side_up=False)
            dev = abs(price / ticker.last - 1.0) if ticker.last > 0 else 1.0
            if dev > self.risk.max_price_deviation:
                raise ExchangeError(
                    f"{symbol}: limit price {price} deviates {dev:.2%} from last {ticker.last} "
                    f"(> max_price_deviation {self.risk.max_price_deviation:.2%}); not sending"
                )
            req = OrderRequest(symbol, side, amount, price, client_tag="coinbot")
        log.info("ORDER %s %s %.8f @ %s", side.value, symbol, amount, req.price or "market")
        res = self.ex.place_order(req)
        return self._wait_terminal(res, symbol, side, amount)

    def _wait_terminal(self, res: OrderResult, symbol: str, side: Side, amount: float) -> OrderResult:
        """Poll until filled/cancelled or timeout; cancel any unfilled rest."""
        deadline = self._clock() + self.cfg.order_timeout_seconds
        while res.status in ("open", "partially_filled") and self._clock() < deadline:
            self._sleep(1.0)
            res = self.ex.get_order(res.order_id, symbol)
        if res.status in ("open", "partially_filled"):
            try:
                self.ex.cancel_order(res.order_id, symbol)
            except ExchangeError as e:  # may have filled in between
                log.warning("cancel %s failed: %s", res.order_id, e)
            res = self.ex.get_order(res.order_id, symbol)
        if res.filled_amount > DUST and (res.avg_price <= 0 or math.isnan(res.avg_price)):
            raise ExchangeError(f"order {res.order_id} filled without a price: {res}")
        log.info(
            "FILLED %s %s %.8f/%.8f avg %.2f fee ¥%.2f status=%s",
            side.value, symbol, res.filled_amount, amount, res.avg_price, res.fee_jpy, res.status,
        )
        return res
