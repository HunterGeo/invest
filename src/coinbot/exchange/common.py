"""Small helpers shared by the exchange adapters and the market-data sources:
a thread-safe min-interval rate limiter, decimal-safe number formatting and plain
data containers for order books and exchange-level fills."""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from decimal import ROUND_DOWN, ROUND_HALF_EVEN, Decimal
from typing import Callable


class RateLimiter:
    """Blocks so that successive ``wait()`` calls are at least ``min_interval`` seconds
    apart (measured between call *starts*). Thread-safe: concurrent callers queue up."""

    def __init__(
        self,
        min_interval: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.min_interval = float(min_interval)
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._next = -math.inf

    def wait(self) -> None:
        if self.min_interval <= 0:
            return
        with self._lock:
            now = self._clock()
            delay = self._next - now
            if delay > 0:
                self._sleep(delay)
                now = max(self._clock(), self._next)
            self._next = now + self.min_interval

    def penalize(self, seconds: float) -> None:
        """Push the next allowed call further out (e.g. after a 429)."""
        with self._lock:
            self._next = max(self._next, self._clock() + seconds)


def decimals_of(step: float) -> int:
    """Number of decimal places implied by a step/tick (1e-8 -> 8, 0.01 -> 2, 1 -> 0)."""
    if step <= 0:
        raise ValueError("step must be > 0")
    d = Decimal(repr(float(step))).normalize()
    return max(0, -d.as_tuple().exponent)  # type: ignore[operator]


def fmt_decimal(value: float, decimals: int, *, round_down: bool = False) -> str:
    """Format ``value`` as a plain decimal string with at most ``decimals`` places:
    no scientific notation, no float artefacts (0.1+0.2 -> "0.3"), trailing zeros
    stripped. ``round_down`` truncates toward zero instead of rounding half-even."""
    if not math.isfinite(value):
        raise ValueError(f"cannot format non-finite number {value!r}")
    q = Decimal(1).scaleb(-decimals)  # 10**-decimals
    d = Decimal(repr(float(value))).quantize(q, rounding=ROUND_DOWN if round_down else ROUND_HALF_EVEN)
    s = format(d, "f")
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    if s in ("-0", ""):
        s = "0"
    return s


@dataclass(frozen=True)
class OrderBook:
    symbol: str
    asks: list[tuple[float, float]]  # (price, amount), best (lowest) first
    bids: list[tuple[float, float]]  # (price, amount), best (highest) first
    time: datetime | None = None

    @property
    def best_ask(self) -> float | None:
        return self.asks[0][0] if self.asks else None

    @property
    def best_bid(self) -> float | None:
        return self.bids[0][0] if self.bids else None


@dataclass(frozen=True)
class ExecutionFill:
    """One exchange-level execution (a row of Coincheck's transactions list)."""

    id: str
    order_id: str
    time: datetime | None
    symbol: str
    side: str  # "buy" | "sell"
    amount: float  # base units, positive
    price: float  # JPY per base unit
    fee: float  # in fee_currency (may be negative = rebate)
    fee_currency: str
    fee_jpy: float
    liquidity: str = ""  # "T" taker | "M" maker
    raw: dict = field(default_factory=dict, compare=False)
