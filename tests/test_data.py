"""Candle sources / store / feed tests (all network faked)."""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest
import requests

from coinbot.data.feed import LiveCandleFeed, load_backtest_data
from coinbot.data.ohlcv import gap_summary, missing_hours, normalize_ohlcv
from coinbot.data.sources import BitbankSource, CoincheckCandleSource
from coinbot.data.store import CandleStore
from coinbot.exchange.base import ExchangeError

H = pd.Timedelta(hours=1)


def bars(start, n, close=100.0, freq="1h"):
    idx = pd.date_range(pd.Timestamp(start, tz="UTC"), periods=n, freq=freq, name="time")
    c = [close + i * 0.0 for i in range(n)] if not callable(close) else [close(t) for t in idx]
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": [1.0] * n}, index=idx)


# ---------------------------------------------------------------------------- bitbank parsing
class FakeResp:
    def __init__(self, payload, status=200):
        self.payload, self.status_code = payload, status

    def json(self):
        return self.payload


class UrlSession:
    def __init__(self, handler):
        self.handler, self.urls = handler, []

    def request(self, method, url, timeout=None, **kw):
        self.urls.append(url)
        r = self.handler(url)
        if isinstance(r, Exception):
            raise r
        return r


BB_PAYLOAD = {"success": 1, "data": {"candlestick": [{"type": "1hour", "ohlcv": [
    ["267600", "267700", "267500", "267650", "1.5000", 1496278800000],
    ["267500", "267500", "267500", "267500", "0.0350", 1496275200000],
]}], "timestamp": 1496300000000}}


def test_bitbank_parse_and_url():
    s = UrlSession(lambda url: FakeResp(BB_PAYLOAD))
    src = BitbankSource(s, min_interval=0, sleep=lambda x: None)
    df = src.fetch_day_1h("btc_jpy", date(2017, 6, 1))
    assert s.urls == ["https://public.bitbank.cc/btc_jpy/candlestick/1hour/20170601"]
    assert list(df.index) == [pd.Timestamp("2017-06-01 00:00", tz="UTC"), pd.Timestamp("2017-06-01 01:00", tz="UTC")]
    assert df.index.name == "time" and all(str(t) == "float64" for t in df.dtypes)
    assert df.iloc[1].tolist() == [267600.0, 267700.0, 267500.0, 267650.0, 1.5]
    # bch is "bcc" on bitbank
    src.fetch_4h("bch_jpy", 2020)
    assert s.urls[-1] == "https://public.bitbank.cc/bcc_jpy/candlestick/4hour/2020"


def test_bitbank_success0_and_errors_are_flagged_and_skipped():
    def handler(url):
        if url.endswith("20200102"):
            return FakeResp({"success": 0, "data": {"code": 10000}})
        if url.endswith("20200103"):
            return requests.ConnectionError("down")
        return FakeResp({"success": 1, "data": {"candlestick": [{"type": "1hour", "ohlcv": [
            ["1", "2", "0.5", "1.5", "3", int(pd.Timestamp(url[-8:], tz="UTC").timestamp() * 1000)]]}]}})

    sleeps = []
    src = BitbankSource(UrlSession(handler), min_interval=0, sleep=sleeps.append, max_retries=1)
    df = src.fetch_1h("btc_jpy", "2020-01-01", "2020-01-04")
    assert [t.day for t in df.index] == [1, 4]
    reasons = {d: r for _, d, r in src.failed}
    assert reasons["2020-01-02"].startswith("success:0") and reasons["2020-01-03"].startswith("error")
    assert sleeps == [1.0]  # one backoff before the single retry


# ---------------------------------------------------------------------------- store
class FakeBitbank:
    """Synthetic bitbank: 24 bars per UTC day from ``first``; ``now`` limits today's bars
    (incl. the still-forming one, like the real API)."""

    name = "bitbank"

    def __init__(self, first="2026-01-01", empty=(), clock=None):
        self.first = pd.Timestamp(first, tz="UTC")
        self.empty = {date.fromisoformat(d) for d in empty}
        self.calls: list[date] = []
        self.probes = 0
        self.failed: list = []
        self.clock = clock

    def first_available(self, pair, from_year=2017, to_year=None):
        self.probes += 1
        return self.first

    def fetch_day_1h(self, pair, day):
        self.calls.append(day)
        if day < self.first.date():
            return None
        if day in self.empty:
            return bars(pd.Timestamp(day), 0)
        df = bars(pd.Timestamp(day), 24, close=lambda t: float(t.day * 100 + t.hour))
        return df[df.index <= self.clock()] if self.clock else df


class Clock:
    def __init__(self, t):
        self.t = pd.Timestamp(t, tz="UTC")

    def __call__(self):
        return self.t


def test_store_incremental_update_fetches_only_missing_days(tmp_path):
    clock = Clock("2026-01-10 05:30")
    bb = FakeBitbank("2026-01-01", clock=clock)
    store = CandleStore(tmp_path, bitbank=bb, clock=clock)
    rep = store.update_history("btc_jpy", start="2026-01-01")
    assert bb.calls == [date(2026, 1, d) for d in range(1, 11)]
    df = store.load("btc_jpy")
    assert len(df) == 9 * 24 + 5  # today's 05:00 bar is still forming -> not stored
    assert df.index[-1] == pd.Timestamp("2026-01-10 04:00", tz="UTC")
    assert rep["new_rows"] == len(df)

    clock.t = pd.Timestamp("2026-01-12 02:10", tz="UTC")
    bb.calls.clear()
    store.update_history("btc_jpy", start="2026-01-01")
    assert sorted(bb.calls) == [date(2026, 1, d) for d in (9, 10, 11, 12)]  # last 2 cached + missing
    df = store.load("btc_jpy")
    assert len(df) == 11 * 24 + 2 and missing_hours(df) == 0
    assert bb.probes == 1  # first-available probe cached in meta
    # nothing new -> only the last two days again
    bb.calls.clear()
    store.update_history("btc_jpy", start="2026-01-01")
    assert sorted(bb.calls) == [date(2026, 1, 11), date(2026, 1, 12)]


def test_store_skips_days_before_listing_and_known_empty_days(tmp_path):
    clock = Clock("2026-01-20 00:30")
    bb = FakeBitbank("2026-01-05", empty=["2026-01-08"], clock=clock)
    store = CandleStore(tmp_path, bitbank=bb, clock=clock)
    store.update_history("sol_jpy", start="2026-01-01")
    assert min(bb.calls) == date(2026, 1, 5)
    assert store.read_meta("sol_jpy")["empty_days"] == ["2026-01-08"]
    s = store.summary("sol_jpy")
    assert s["missing"] == 24 and s["largest_gaps"][0][2] == 24
    bb.calls.clear()
    store.update_history("sol_jpy", start="2026-01-01")
    assert date(2026, 1, 8) not in bb.calls and min(bb.calls) == date(2026, 1, 18)


def test_store_csv_round_trip_and_range_filter(tmp_path):
    store = CandleStore(tmp_path)
    df = bars("2026-01-01", 48, close=lambda t: 0.000669 + t.hour * 1e-6)
    df["volume"] = 12345.67891234
    store.save("shib_jpy", df)
    back = store.load("shib_jpy")
    pd.testing.assert_frame_equal(back, normalize_ohlcv(df), check_freq=False)
    part = store.load("shib_jpy", start="2026-01-01 10:00", end="2026-01-02 00:00")
    assert part.index[0].hour == 10 and len(part) == 14
    assert store.load("nope_jpy").empty


def test_merge_newer_rows_win(tmp_path):
    store = CandleStore(tmp_path)
    store.save("btc_jpy", bars("2026-01-01", 5, close=1.0))
    store.merge("btc_jpy", bars("2026-01-01 03:00", 4, close=2.0))
    df = store.load("btc_jpy")
    assert df["close"].tolist() == [1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0]


def test_gap_summary():
    df = pd.concat([bars("2026-01-01", 3), bars("2026-01-01 06:00", 2)])
    g = gap_summary(df)
    assert g["rows"] == 5 and g["missing"] == 3
    assert g["largest_gaps"][0] == (pd.Timestamp("2026-01-01 02:00", tz="UTC"), pd.Timestamp("2026-01-01 06:00", tz="UTC"), 3)


# ---------------------------------------------------------------------------- feed
def test_load_backtest_data_updates_once_then_uses_cache(tmp_path):
    clock = Clock("2026-01-10 05:30")
    bb = FakeBitbank("2026-01-01", clock=clock)
    store = CandleStore(tmp_path, bitbank=bb, clock=clock)
    out = load_backtest_data(["btc_jpy"], "2026-01-01", "2026-01-05", store)
    assert len(out["btc_jpy"]) == 96 and out["btc_jpy"].index[-1] == pd.Timestamp("2026-01-04 23:00", tz="UTC")
    n = len(bb.calls)
    out2 = load_backtest_data(["btc_jpy"], "2026-01-02", "2026-01-05", store)
    assert len(bb.calls) == n and len(out2["btc_jpy"]) == 72


class FakeCandleExchange:
    def __init__(self, df=None, fail=False):
        self.df, self.fail, self.calls = df, fail, 0

    def get_candles(self, symbol, unit_seconds=3600, limit=300, now=None):
        self.calls += 1
        if self.fail:
            raise ExchangeError("down", retryable=True)
        return self.df.copy()


class ExplodingBitbank:
    failed: list = []

    def __getattr__(self, name):
        raise AssertionError(f"bitbank must not be used here ({name})")


def test_live_feed_splices_with_coincheck_precedence_and_closed_bars_only(tmp_path):
    store = CandleStore(tmp_path, bitbank=ExplodingBitbank())
    store.save("btc_jpy", bars("2026-11-28 00:00", 24 * 3 + 11, close=100.0))  # .. 2026-12-01 10:00
    native = bars("2026-12-01 08:00", 6, close=200.0)  # 08:00 .. 13:00 (13:00 still forming)
    feed = LiveCandleFeed(store, FakeCandleExchange(native))
    now = pd.Timestamp("2026-12-01 13:19", tz="UTC")
    df = feed.refresh("btc_jpy", now)
    assert df.index[0] == pd.Timestamp("2026-11-28 00:00", tz="UTC")
    assert df.index[-1] == pd.Timestamp("2026-12-01 12:00", tz="UTC")  # forming 13:00 excluded
    assert missing_hours(df) == 0 and df.index.is_unique and df.index.is_monotonic_increasing
    assert (df.loc["2026-12-01 08:00":, "close"] == 200.0).all()
    assert (df.loc[:"2026-12-01 07:00", "close"] == 100.0).all()
    persisted = store.load("btc_jpy", source="coincheck")
    assert persisted.index[0] == pd.Timestamp("2026-12-01 08:00", tz="UTC") and persisted.index[-1] == pd.Timestamp("2026-12-01 12:00", tz="UTC")
    # polling again within the hour: latest closed bar already stored -> no new request
    ex = feed.exchange
    feed.refresh("btc_jpy", now + pd.Timedelta(minutes=5))
    assert ex.calls == 1
    feed.refresh("btc_jpy", pd.Timestamp("2026-12-01 14:00:05", tz="UTC"))  # new bar due
    assert ex.calls == 2

    # exchange down: still returns the spliced, closed series from the cache
    feed2 = LiveCandleFeed(store, FakeCandleExchange(fail=True))
    df2 = feed2.refresh("btc_jpy", pd.Timestamp("2026-12-01 14:05", tz="UTC"))
    assert df2.index[-1] == pd.Timestamp("2026-12-01 13:00", tz="UTC") and df2.loc["2026-12-01 09:00", "close"] == 200.0


def test_live_feed_fills_history_gap_from_bitbank_at_most_once_per_interval(tmp_path):
    clock = Clock("2026-01-12 03:10")
    bb = FakeBitbank("2026-01-01", clock=clock)
    store = CandleStore(tmp_path, bitbank=bb, clock=clock)
    store.save("btc_jpy", bars("2026-01-01", 48, close=1.0))  # history ends 2026-01-02 23:00
    native = bars("2026-01-11 12:00", 16, close=2.0)  # 2026-01-11 12:00 .. 2026-01-12 03:00 (forming)
    ex = FakeCandleExchange(native)
    feed = LiveCandleFeed(store, ex, history_start="2026-01-01")
    df = feed.refresh("btc_jpy", clock.t)
    assert bb.calls and min(bb.calls) == date(2026, 1, 1)  # update_history was triggered
    assert missing_hours(df) == 0 and df.index[-1] == pd.Timestamp("2026-01-12 02:00", tz="UTC")
    assert df.loc["2026-01-11 12:00", "close"] == 2.0
    n = len(bb.calls)
    feed.refresh("btc_jpy", clock.t + pd.Timedelta(minutes=5))
    assert len(bb.calls) == n  # no gap any more -> no new download


def test_coincheck_candle_source_delegates_to_exchange():
    ex = FakeCandleExchange(bars("2026-01-01", 3))
    assert len(CoincheckCandleSource(ex).fetch_recent_1h("btc_jpy")) == 3 and ex.calls == 1


def test_store_update_history_from_coincheck_keeps_closed_bars_only(tmp_path):
    clock = Clock("2026-12-01 13:19")
    ex = FakeCandleExchange(bars("2026-12-01 08:00", 6, close=5.0))  # incl. forming 13:00
    store = CandleStore(tmp_path, coincheck=CoincheckCandleSource(ex), clock=clock)
    rep = store.update_history("btc_jpy", source="coincheck")
    df = store.load("btc_jpy", source="coincheck")
    assert rep["new_rows"] == 5 and df.index[-1] == pd.Timestamp("2026-12-01 12:00", tz="UTC")
    with pytest.raises(ValueError):
        store.update_history("btc_jpy", source="nope")
