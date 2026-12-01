"""Local CSV candle cache: one file per (source, pair, timeframe), e.g.
``data/cache/bitbank_btc_jpy_1h.csv`` (+ a small ``.meta.json`` sidecar recording the
first bar the source has and the days known to be empty, so incremental updates never
re-download them). Only CLOSED bars are written."""

from __future__ import annotations

import json
import logging
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

import pandas as pd

from coinbot.data.ohlcv import combine_prefer_last, empty_ohlcv, gap_summary, normalize_ohlcv
from coinbot.data.sources import BitbankSource, CoincheckCandleSource, SourceError, _as_date, daterange

log = logging.getLogger("coinbot.data.store")

HOUR = pd.Timedelta(hours=1)


def _utcnow() -> pd.Timestamp:
    return pd.Timestamp.now(tz="UTC")


def _ts(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


class CandleStore:
    def __init__(
        self,
        root: str | Path = "data/cache",
        *,
        bitbank: BitbankSource | None = None,
        coincheck: CoincheckCandleSource | None = None,
        clock: Callable[[], pd.Timestamp] = _utcnow,
        checkpoint_days: int = 60,
    ) -> None:
        self.root = Path(root)
        self._bitbank = bitbank
        self._coincheck = coincheck
        self._clock = clock
        self.checkpoint_days = checkpoint_days
        # path -> ((mtime_ns, size), frame): avoids re-parsing big CSVs on every poll
        self._cache: dict[Path, tuple[tuple[int, int], pd.DataFrame]] = {}

    # ------------------------------------------------------------------ sources (lazy)
    @property
    def bitbank(self) -> BitbankSource:
        if self._bitbank is None:
            self._bitbank = BitbankSource()
        return self._bitbank

    @property
    def coincheck(self) -> CoincheckCandleSource:
        if self._coincheck is None:
            self._coincheck = CoincheckCandleSource()
        return self._coincheck

    # ------------------------------------------------------------------ files
    def path(self, pair: str, source: str = "bitbank", tf: str = "1h") -> Path:
        return self.root / f"{source}_{pair}_{tf}.csv"

    def _meta_path(self, pair: str, source: str, tf: str) -> Path:
        return self.root / f"{source}_{pair}_{tf}.meta.json"

    def read_meta(self, pair: str, source: str = "bitbank", tf: str = "1h") -> dict:
        p = self._meta_path(pair, source, tf)
        if not p.exists():
            return {}
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            log.warning("ignoring unreadable meta file %s", p)
            return {}

    def write_meta(self, pair: str, meta: dict, source: str = "bitbank", tf: str = "1h") -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        p = self._meta_path(pair, source, tf)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(meta, indent=1, sort_keys=True), encoding="utf-8")
        os.replace(tmp, p)

    def load(
        self,
        pair: str,
        start: str | pd.Timestamp | datetime | None = None,
        end: str | pd.Timestamp | datetime | None = None,
        source: str = "bitbank",
        tf: str = "1h",
    ) -> pd.DataFrame:
        """Cached bars with ``start <= time < end`` (bounds optional, UTC)."""
        p = self.path(pair, source, tf)
        try:
            st = p.stat()
        except FileNotFoundError:
            return empty_ohlcv()
        key = (st.st_mtime_ns, st.st_size)
        hit = self._cache.get(p)
        if hit is not None and hit[0] == key:
            df = hit[1]
        else:
            df = pd.read_csv(p, index_col="time")
            df.index = pd.to_datetime(df.index, utc=True, format="ISO8601")
            df = normalize_ohlcv(df)
            self._cache[p] = (key, df)
        if start is not None:
            df = df[df.index >= _ts(start)]
        if end is not None:
            df = df[df.index < _ts(end)]
        return df.copy()

    def save(self, pair: str, df: pd.DataFrame, source: str = "bitbank", tf: str = "1h") -> None:
        """Overwrite the cache file atomically."""
        self.root.mkdir(parents=True, exist_ok=True)
        p = self.path(pair, source, tf)
        tmp = p.with_suffix(".csv.tmp")
        out = normalize_ohlcv(df)
        out.index = out.index.strftime("%Y-%m-%dT%H:%M:%SZ")
        out.index.name = "time"
        out.to_csv(tmp, float_format="%.12g")
        os.replace(tmp, p)
        self._cache.pop(p, None)

    def merge(self, pair: str, df: pd.DataFrame, source: str = "bitbank", tf: str = "1h") -> pd.DataFrame:
        """Add/replace bars (``df`` wins on overlap), persist, return the full frame."""
        merged = combine_prefer_last(self.load(pair, source=source, tf=tf), df)
        if len(df):
            self.save(pair, merged, source, tf)
        return merged

    # ------------------------------------------------------------------ updating
    def update_history(
        self,
        pair: str,
        source: str = "bitbank",
        start: str | date | pd.Timestamp = "2019-01-01",
        end: str | date | pd.Timestamp | None = None,
        progress: Callable[[date, int], None] | None = None,
    ) -> dict:
        """Incrementally bring the 1h cache for ``pair`` up to date.

        bitbank: fetch only UTC days in ``[start, end]`` that are not cached yet (and
        not known-empty), plus always the last 2 cached days (to complete bars that
        were still forming when last fetched). Days before the pair's first bitbank bar
        are skipped (found with one 4h-year probe per year). Returns a small report.

        coincheck: merge the latest 300 closed bars (no paging back is possible).
        """
        now = self._clock()
        if source == "coincheck":
            df = self.coincheck.fetch_recent_1h(pair, now=now)
            df = df[df.index + HOUR <= now]
            before = len(self.load(pair, source="coincheck"))
            merged = self.merge(pair, df, source="coincheck")
            return {"pair": pair, "source": source, "fetched_days": 0, "new_rows": len(merged) - before, "failed": []}
        if source != "bitbank":
            raise ValueError(f"unknown candle source {source!r}")

        src = self.bitbank
        today = now.date()
        start_d = _as_date(start)
        end_d = min(_as_date(end), today) if end is not None else today
        meta = self.read_meta(pair, source)
        empty_days = set(meta.get("empty_days", []))

        # where does bitbank's data for this pair begin?
        first = meta.get("first_available")
        probe_from = meta.get("probe_from_year")
        if first is None and (probe_from is None or start_d.year < probe_from or meta.get("probe_to_year", 0) < today.year):
            try:
                fa = src.first_available(pair, from_year=start_d.year, to_year=today.year)
            except SourceError as e:
                raise SourceError(f"cannot probe bitbank history for {pair}: {e}") from e
            first = fa.isoformat() if fa is not None else None
            meta.update(first_available=first, probe_from_year=start_d.year, probe_to_year=today.year)
            self.write_meta(pair, meta, source)
        elif first is not None and probe_from is not None and start_d.year < probe_from:
            # requested range starts before what we probed: probe the earlier years
            fa = src.first_available(pair, from_year=start_d.year, to_year=probe_from - 1)
            if fa is not None:
                first = fa.isoformat()
            meta.update(first_available=first, probe_from_year=start_d.year)
            self.write_meta(pair, meta, source)
        if first is None:
            log.info("bitbank has no data for %s", pair)
            return {"pair": pair, "source": source, "fetched_days": 0, "new_rows": 0, "failed": [], "note": "no data"}
        start_d = max(start_d, _ts(first).date())

        existing = self.load(pair, source=source)
        present = set(existing.index.date) if len(existing) else set()
        refetch: set[date] = set()
        if present:
            last_day = max(present)
            refetch = {last_day - timedelta(days=1), last_day}
        wanted = [
            d
            for d in daterange(start_d, end_d)
            if (d not in present and d.isoformat() not in empty_days) or d in refetch
        ]
        log.info("bitbank %s: %d day(s) to fetch (%s .. %s)", pair, len(wanted), start_d, end_d)

        n_fail_before = len(src.failed)
        new_parts: list[pd.DataFrame] = []
        rows_before = len(existing)
        merged = existing
        for i, d in enumerate(wanted, 1):
            try:
                df = src.fetch_day_1h(pair, d)
            except SourceError as e:
                log.warning("bitbank %s %s: %s", pair, d, e)
                src.failed.append((pair, d.isoformat(), f"error: {e}"))
                continue
            if df is None or df.empty:
                # never mark recent days empty: they may simply not be published yet
                if d < today - timedelta(days=2):
                    empty_days.add(d.isoformat())
            else:
                new_parts.append(df[df.index + HOUR <= now])  # closed bars only
            if progress:
                progress(d, 0 if df is None else len(df))
            if new_parts and (i % self.checkpoint_days == 0 or i == len(wanted)):
                merged = combine_prefer_last(merged, *new_parts)
                new_parts = []
                self.save(pair, merged, source)
        if new_parts:
            merged = combine_prefer_last(merged, *new_parts)
            self.save(pair, merged, source)
        meta["empty_days"] = sorted(empty_days)
        meta["updated"] = now.isoformat()
        self.write_meta(pair, meta, source)
        return {
            "pair": pair,
            "source": source,
            "fetched_days": len(wanted),
            "new_rows": len(merged) - rows_before,
            "failed": src.failed[n_fail_before:],
        }

    def summary(self, pair: str, source: str = "bitbank", tf: str = "1h") -> dict:
        """Rows, first/last bar, missing bars and largest gaps of the cached series."""
        return gap_summary(self.load(pair, source=source, tf=tf), freq=tf)


def utc_today() -> date:
    return datetime.now(timezone.utc).date()
