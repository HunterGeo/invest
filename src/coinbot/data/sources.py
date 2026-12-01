"""Historical / recent candle sources.

* :class:`BitbankSource` — bitbank's official public candlestick API (JPY pairs, long
  history: BTC 1h from 2017-02-24). One HTTP call per UTC day for 1h candles (verified
  2026-12-01: the ``YYYYMMDD`` file holds the 24 bars opening 00:00..23:00 **UTC**, the
  timestamp is the bar OPEN time in ms) or one call per year for 4h candles. Days before
  a pair was listed return either ``success:1`` with no rows or ``success:0``
  (``code 10000``); both are treated as "no data".
* :class:`CoincheckCandleSource` — Coincheck's own (undocumented) chart endpoint, at most
  300 recent closed bars, no paging back. Used to splice exchange-native bars on top of
  the bitbank history (see :mod:`coinbot.data.feed`).

Coincheck pairs that bitbank also lists as ``*_jpy`` (checked 2026-12-01): btc, eth, xrp,
sol (from 2024-11-21), mona, bch (``bcc_jpy`` on bitbank), avax, chz, doge, grt, imx,
mana, mask, trx, sui, dai. Not on bitbank: etc, lsk, xem, iost, shib, fnct, wbtc, bril,
pepe, fpl — those only get Coincheck-native history.
"""

from __future__ import annotations

import logging
import time
from datetime import date, datetime, timedelta, timezone
from typing import Callable

import pandas as pd
import requests

from coinbot.data.ohlcv import empty_ohlcv, normalize_ohlcv, ohlcv_from_rows
from coinbot.exchange.common import RateLimiter

log = logging.getLogger("coinbot.data.sources")

BITBANK_PUBLIC_URL = "https://public.bitbank.cc"

# Coincheck symbol -> bitbank symbol where they differ.
BITBANK_PAIR_ALIASES = {"bch_jpy": "bcc_jpy"}

# Coincheck order-book pairs that bitbank lists too (see module docstring).
BITBANK_SUPPORTED = {
    "btc_jpy", "eth_jpy", "xrp_jpy", "sol_jpy", "mona_jpy", "bch_jpy", "avax_jpy", "chz_jpy",
    "doge_jpy", "grt_jpy", "imx_jpy", "mana_jpy", "mask_jpy", "trx_jpy", "sui_jpy", "dai_jpy",
}

_RETRY_STATUS = {429, 500, 502, 503, 504}


def _as_date(d: date | datetime | str | pd.Timestamp) -> date:
    if isinstance(d, str):
        d = pd.Timestamp(d)
    if isinstance(d, pd.Timestamp):
        if d.tzinfo is not None:
            d = d.tz_convert("UTC")
        return d.date()
    if isinstance(d, datetime):
        if d.tzinfo is not None:
            d = d.astimezone(timezone.utc)
        return d.date()
    return d


def daterange(start: date, end: date) -> list[date]:
    """Inclusive list of days."""
    n = (end - start).days
    return [start + timedelta(days=i) for i in range(n + 1)] if n >= 0 else []


class SourceError(RuntimeError):
    pass


class BitbankSource:
    """bitbank public candles. ``min_interval`` spaces successive calls (>= 0.2 s)."""

    name = "bitbank"

    def __init__(
        self,
        session: requests.Session | None = None,
        *,
        base_url: str = BITBANK_PUBLIC_URL,
        min_interval: float = 0.25,
        timeout: float = 15.0,
        max_retries: int = 4,
        backoff: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.session = session or requests.Session()
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff = backoff
        self._sleep = sleep
        self._limiter = RateLimiter(max(min_interval, 0.0), sleep=sleep)
        # (pair, day-or-year, reason) for every request that returned success:0 or failed
        self.failed: list[tuple[str, str, str]] = []

    @staticmethod
    def remote_pair(pair: str) -> str:
        return BITBANK_PAIR_ALIASES.get(pair, pair)

    # ------------------------------------------------------------------ http
    def _get_json(self, path: str) -> dict:
        url = f"{self.base_url}/{path.lstrip('/')}"
        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._limiter.wait()
            try:
                r = self.session.request("GET", url, timeout=self.timeout)
            except (requests.ConnectionError, requests.Timeout) as e:
                last_err = e
            else:
                if r.status_code in _RETRY_STATUS:
                    last_err = SourceError(f"HTTP {r.status_code} for {url}")
                else:
                    try:
                        return r.json()
                    except ValueError as e:
                        if r.status_code >= 400:
                            raise SourceError(f"HTTP {r.status_code} for {url}") from e
                        last_err = SourceError(f"non-JSON response for {url}")
            if attempt < self.max_retries:
                self._sleep(self.backoff * (2**attempt))
        raise SourceError(f"bitbank GET {url} failed after {self.max_retries + 1} attempts: {last_err}")

    @staticmethod
    def parse_candlestick(payload: dict) -> pd.DataFrame | None:
        """Parse a candlestick payload; None if ``success`` is not 1."""
        if not isinstance(payload, dict) or payload.get("success") != 1:
            return None
        rows = []
        for block in payload.get("data", {}).get("candlestick", []) or []:
            for o, h, l, c, v, ts in block.get("ohlcv", []) or []:
                rows.append((ts, o, h, l, c, v))
        return ohlcv_from_rows(rows, time_unit="ms")

    # ------------------------------------------------------------------ public api
    def fetch_day_1h(self, pair: str, day: date | str) -> pd.DataFrame | None:
        """1h bars of one UTC day (may include the still-forming bar for today).
        Returns None when bitbank answers ``success:0`` (no data / unknown pair)."""
        d = _as_date(day)
        payload = self._get_json(f"{self.remote_pair(pair)}/candlestick/1hour/{d:%Y%m%d}")
        df = self.parse_candlestick(payload)
        if df is None:
            self.failed.append((pair, d.isoformat(), f"success:0 {payload.get('data')}"))
        return df

    def fetch_1h(
        self,
        pair: str,
        start_date: date | str,
        end_date: date | str,
        progress: Callable[[date, int], None] | None = None,
    ) -> pd.DataFrame:
        """1h bars for every UTC day in ``[start_date, end_date]`` (one call per day).
        Days with ``success:0`` or a persistent network error are skipped and recorded
        in ``self.failed``."""
        parts: list[pd.DataFrame] = []
        for d in daterange(_as_date(start_date), _as_date(end_date)):
            try:
                df = self.fetch_day_1h(pair, d)
            except SourceError as e:
                log.warning("bitbank %s %s: %s", pair, d, e)
                self.failed.append((pair, d.isoformat(), f"error: {e}"))
                df = None
            if df is not None and len(df):
                parts.append(df)
            if progress:
                progress(d, 0 if df is None else len(df))
        return normalize_ohlcv(pd.concat(parts)) if parts else empty_ohlcv()

    def fetch_4h(self, pair: str, year: int) -> pd.DataFrame:
        """4h bars of one calendar year (one call). Empty frame if no data."""
        payload = self._get_json(f"{self.remote_pair(pair)}/candlestick/4hour/{int(year)}")
        df = self.parse_candlestick(payload)
        if df is None:
            self.failed.append((pair, str(year), f"success:0 {payload.get('data')}"))
            return empty_ohlcv()
        return df

    def first_available(self, pair: str, from_year: int = 2017, to_year: int | None = None) -> pd.Timestamp | None:
        """Open time of the first bar bitbank has for ``pair`` (probing one 4h-year file
        per year from ``from_year``), or None if there is no data at all."""
        to_year = to_year or datetime.now(timezone.utc).year
        for y in range(int(from_year), int(to_year) + 1):
            df = self.fetch_4h(pair, y)
            if len(df):
                return df.index[0]
        return None


class CoincheckCandleSource:
    """Recent closed bars from Coincheck's chart endpoint (max 300, newest first upstream)."""

    name = "coincheck"

    def __init__(self, exchange=None) -> None:
        if exchange is None:
            from coinbot.exchange.coincheck import CoincheckExchange

            exchange = CoincheckExchange()
        self.exchange = exchange

    def fetch_recent_1h(self, pair: str, now: pd.Timestamp | datetime | None = None, limit: int = 300) -> pd.DataFrame:
        return self.exchange.get_candles(pair, 3600, limit, now=now)
