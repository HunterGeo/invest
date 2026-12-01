"""Shared plain data types used across the bot.

Conventions (apply everywhere in the codebase):
- Symbols are Coincheck pair strings, lower-case: "btc_jpy", "eth_jpy", ...
- All timestamps are timezone-aware UTC ``pd.Timestamp`` / ``datetime``.
- Candle DataFrames have a UTC ``DatetimeIndex`` named ``time`` holding the bar OPEN time,
  and float columns ``open, high, low, close, volume``. A bar is "closed" once
  ``time + timeframe <= now``.
- Prices are JPY per 1 unit of base asset; amounts are base-asset units (e.g. BTC).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class Side(str, Enum):
    BUY = "buy"
    SELL = "sell"


class Style(str, Enum):
    CONSERVATIVE = "conservative"
    AGGRESSIVE = "aggressive"


OHLCV_COLUMNS = ["open", "high", "low", "close", "volume"]


@dataclass(frozen=True)
class Ticker:
    symbol: str
    last: float
    bid: float
    ask: float
    time: datetime

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2.0


@dataclass(frozen=True)
class OrderRequest:
    """What the execution layer asks an exchange to do.

    ``amount`` is always in base units. For a market BUY the exchange adapter is
    responsible for converting to the quote (JPY) amount if the venue requires it.
    ``price`` is None for market orders.
    """

    symbol: str
    side: Side
    amount: float
    price: float | None = None
    post_only: bool = False
    client_tag: str = ""


@dataclass
class OrderResult:
    order_id: str
    symbol: str
    side: Side
    requested_amount: float
    filled_amount: float = 0.0
    avg_price: float = 0.0
    fee_jpy: float = 0.0
    status: str = "open"  # open | filled | partially_filled | cancelled | rejected
    raw: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Fill:
    """A fill attributed to a sleeve (virtual sub-account)."""

    time: datetime
    sleeve: str
    symbol: str
    side: Side
    amount: float
    price: float
    fee_jpy: float
    reason: str = ""  # "signal" | "stop" | "risk" | "rebalance"
