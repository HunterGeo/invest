"""Candle feeds for backtests and the live/paper runner.

Price basis: the long history comes from **bitbank** (another Japanese JPY venue)
because Coincheck's own candle endpoint only returns the latest 300 bars. The two
venues' hourly closes differ slightly: measured over 109 common hours ending 2026-12-01,
Coincheck/bitbank - 1 was BTC mean -2.5 bp (95% of |diff| <= 10.5 bp, max 19 bp) and
SOL mean -3.8 bp (95% <= 60 bp, max 111 bp; Coincheck SOL trades thinly in some hours). The
spliced series is therefore fine for indicator warm-up and backtests, but fills/marks
must always use live Coincheck prices. Where both sources
have a bar, the Coincheck bar wins, and Coincheck bars seen live are persisted (source
"coincheck") so exchange-native history accumulates over time.
"""

from __future__ import annotations

import logging
from datetime import datetime

import pandas as pd

from coinbot.core.timeframes import drop_unclosed
from coinbot.data.ohlcv import combine_prefer_last
from coinbot.data.sources import BITBANK_SUPPORTED, SourceError
from coinbot.data.store import CandleStore
from coinbot.exchange.base import ExchangeError

log = logging.getLogger("coinbot.data.feed")

HOUR = pd.Timedelta(hours=1)


def _ts(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def load_backtest_data(
    pairs: list[str],
    start: str | pd.Timestamp | datetime,
    end: str | pd.Timestamp | datetime | None,
    store: CandleStore,
    *,
    source: str = "bitbank",
    update: bool = True,
) -> dict[str, pd.DataFrame]:
    """1h OHLCV per pair for ``start <= time < end`` from the local cache, downloading
    whatever is missing first (unless ``update=False`` or the cache already covers the
    range). Only closed bars are ever cached."""
    start_ts = _ts(start)
    now = pd.Timestamp.now(tz="UTC")
    end_ts = _ts(end) if end is not None else now
    out: dict[str, pd.DataFrame] = {}
    for pair in pairs:
        if update and _needs_update(store, pair, source, start_ts, min(end_ts, now)):
            try:
                rep = store.update_history(pair, source=source, start=start_ts.date(), end=min(end_ts, now).date())
                if rep.get("failed"):
                    log.warning("%s: %d day(s) failed to download: %s", pair, len(rep["failed"]), rep["failed"][:5])
            except SourceError as e:
                log.error("could not update %s history: %s (using cache as is)", pair, e)
        out[pair] = store.load(pair, start_ts, end_ts, source=source)
    return out


def _needs_update(store: CandleStore, pair: str, source: str, start: pd.Timestamp, end: pd.Timestamp) -> bool:
    df = store.load(pair, source=source)
    if df.empty:
        return True
    meta = store.read_meta(pair, source)
    first_avail = _ts(meta["first_available"]) if meta.get("first_available") else None
    # first_available comes from a 4h probe, so the first 1h bar may be a few hours later
    covers_start = df.index[0] <= start or (
        first_avail is not None and df.index[0] < max(start, first_avail).floor("D") + pd.Timedelta(days=1)
    )
    last_needed = end.floor("h") - HOUR  # last bar that can be closed by ``end``
    covers_end = df.index[-1] >= last_needed
    return not (covers_start and covers_end)


class LiveCandleFeed:
    """Continuous closed 1h history for the runner: bitbank history spliced with
    Coincheck's own recent closed bars (Coincheck wins on overlap)."""

    def __init__(
        self,
        store: CandleStore,
        exchange,
        *,
        history_source: str = "bitbank",
        history_start: str = "2019-01-01",
        auto_update_history: bool = True,
        history_update_interval: pd.Timedelta = pd.Timedelta(hours=6),
        max_bars: int | None = None,
        native_refetch_interval: pd.Timedelta = pd.Timedelta(minutes=15),
    ) -> None:
        self.store = store
        self.exchange = exchange
        self.history_source = history_source
        self.history_start = history_start
        self.auto_update_history = auto_update_history
        self.history_update_interval = history_update_interval
        self.max_bars = max_bars
        self.native_refetch_interval = native_refetch_interval
        self._last_history_update: dict[str, pd.Timestamp] = {}
        self._last_native_fetch: dict[str, pd.Timestamp] = {}

    def refresh(self, pair: str, now: datetime | pd.Timestamp | None = None) -> pd.DataFrame:
        now_ts = _ts(now) if now is not None else pd.Timestamp.now(tz="UTC")
        native_all = self.store.load(pair, source="coincheck")
        if self._should_fetch_native(pair, native_all, now_ts):
            try:
                native = self.exchange.get_candles(pair, 3600, 300, now=now_ts)
                native = drop_unclosed(native, "1h", now_ts)
                self._last_native_fetch[pair] = now_ts
                if len(native):
                    native_all = self.store.merge(pair, native, source="coincheck")
            except (ExchangeError, OSError) as e:
                log.warning("coincheck candles for %s unavailable (%s); using cached bars", pair, e)

        hist = self.store.load(pair, source=self.history_source)
        if self._history_gap(hist, native_all, now_ts) and self._may_update(pair, now_ts):
            self._last_history_update[pair] = now_ts
            try:
                self.store.update_history(pair, source=self.history_source, start=self.history_start)
                hist = self.store.load(pair, source=self.history_source)
            except (SourceError, OSError) as e:
                log.warning("history update for %s failed: %s", pair, e)

        out = drop_unclosed(combine_prefer_last(hist, native_all), "1h", now_ts)
        if self.max_bars:
            out = out.tail(self.max_bars)
        return out

    # ------------------------------------------------------------------ helpers
    def _should_fetch_native(self, pair: str, native: pd.DataFrame, now: pd.Timestamp) -> bool:
        """Fetch when the latest closed bar is not stored yet, or periodically anyway."""
        last_closed = now.floor("h") - HOUR
        if native.empty or native.index[-1] < last_closed:
            return True
        last = self._last_native_fetch.get(pair)
        return last is None or now - last >= self.native_refetch_interval

    def _history_gap(self, hist: pd.DataFrame, native: pd.DataFrame, now: pd.Timestamp) -> bool:
        """True if bitbank history does not reach the first Coincheck bar (or there is
        no Coincheck data and history is stale) — i.e. the spliced series would have a hole."""
        if not self.auto_update_history:
            return False
        if hist.empty:
            return True
        joint = native.index[0] if len(native) else now.floor("h") - HOUR
        return hist.index[-1] + HOUR < joint

    def _may_update(self, pair: str, now: pd.Timestamp) -> bool:
        if self.history_source == "bitbank" and pair not in BITBANK_SUPPORTED:
            return False
        last = self._last_history_update.get(pair)
        return last is None or now - last >= self.history_update_interval
