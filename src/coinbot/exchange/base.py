"""Exchange interface. ``CoincheckExchange`` (live) and ``PaperExchange`` (simulated
fills on live public prices) both implement it, so the runner does not care which one
it talks to."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from coinbot.core.types import OrderRequest, OrderResult, Ticker


@dataclass(frozen=True)
class MarketRules:
    symbol: str
    min_amount: float  # minimum order size in base units
    amount_step: float  # amount precision (e.g. 1e-8)
    price_tick: float  # price precision in JPY
    min_notional_jpy: float = 0.0  # minimum order value in JPY
    maker_fee: float = 0.0  # fraction, e.g. 0.0 or 0.0005 (negative = rebate)
    taker_fee: float = 0.0

    def round_amount(self, amount: float) -> float:
        """Round DOWN to the amount step."""
        steps = int(amount / self.amount_step + 1e-9)
        return round(steps * self.amount_step, 12)

    def round_price(self, price: float, side_up: bool) -> float:
        """Round to tick; up (for sells resting above) or down (for buys resting below)."""
        import math

        q = price / self.price_tick
        q = math.ceil(q - 1e-9) if side_up else math.floor(q + 1e-9)
        return round(q * self.price_tick, 10)

    def is_tradable(self, amount: float, price: float) -> bool:
        return amount + 1e-12 >= self.min_amount and amount * price + 1e-9 >= self.min_notional_jpy


class ExchangeError(RuntimeError):
    """Any exchange/API failure. ``retryable`` hints whether trying again may help."""

    def __init__(self, msg: str, *, retryable: bool = False, payload: object = None) -> None:
        super().__init__(msg)
        self.retryable = retryable
        self.payload = payload


class OrderStateUnknown(ExchangeError):
    """A new-order request may or may not have reached the exchange (timeout, dropped
    connection, 5xx). Never resend blindly: look for it with ``find_recent_order`` first."""

    def __init__(self, msg: str, *, payload: object = None) -> None:
        super().__init__(msg, retryable=False, payload=payload)


class Exchange(ABC):
    name: str = "base"

    # ------------------------------------------------------------------ optional
    def available_balances(self) -> dict[str, float]:
        """Balances NOT locked in open orders. Default: same as get_balances()."""
        return self.get_balances()

    def find_recent_order(self, symbol: str, side, amount: float, since) -> OrderResult | None:
        """After OrderStateUnknown: the matching order placed at/after ``since``, if any.
        Default (venues that never raise OrderStateUnknown): None."""
        return None

    @abstractmethod
    def market_rules(self, symbol: str) -> MarketRules: ...

    @abstractmethod
    def get_ticker(self, symbol: str) -> Ticker: ...

    @abstractmethod
    def get_balances(self) -> dict[str, float]:
        """Total balances by lower-case currency code, e.g. {"jpy": 1e5, "btc": 0.01}.
        "Total" = available + reserved in open orders."""

    @abstractmethod
    def place_order(self, req: OrderRequest) -> OrderResult: ...

    @abstractmethod
    def cancel_order(self, order_id: str, symbol: str) -> None: ...

    @abstractmethod
    def get_order(self, order_id: str, symbol: str) -> OrderResult:
        """Current status incl. filled_amount / avg_price / fee_jpy aggregated over fills."""

    @abstractmethod
    def open_orders(self, symbol: str | None = None) -> list[OrderResult]: ...
