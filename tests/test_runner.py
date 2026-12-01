"""Runner fresh start: taking over coins in kind (e.g. an account that is all BTC)."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from coinbot.config import BotConfig, StrategySpec
from coinbot.core.types import Style, Ticker
from coinbot.exchange.base import Exchange, MarketRules
from coinbot.exchange.paper import PaperExchange
from coinbot.live.execution import PendingOrder
from coinbot.live.runner import Runner
from coinbot.live.state import StateStore

NOW = datetime(2026, 12, 1, tzinfo=timezone.utc)
PX = {"btc_jpy": 10_000_000.0, "eth_jpy": 300_000.0}
MIN = {"btc_jpy": 0.001, "eth_jpy": 0.01}


class PublicFake(Exchange):
    name = "public-fake"

    def market_rules(self, symbol):
        return MarketRules(symbol, MIN[symbol], 1e-8, 1.0, 500.0, 0.0, 0.0)

    def get_ticker(self, symbol):
        p = PX[symbol]
        return Ticker(symbol, p, p - 1000, p + 1000, NOW)

    def get_balances(self):  # pragma: no cover - never called on the public source
        return {}

    def place_order(self, req):  # pragma: no cover
        raise AssertionError

    def cancel_order(self, order_id, symbol):  # pragma: no cover
        raise AssertionError

    def get_order(self, order_id, symbol):  # pragma: no cover
        raise AssertionError

    def open_orders(self, symbol=None):  # pragma: no cover
        return []


def _cfg(**kw) -> BotConfig:
    cfg = BotConfig(
        capital_jpy=kw.pop("capital_jpy", 0.0),
        capital_assets=kw.pop("capital_assets", {"btc": 0.03}),
        strategies=kw.pop(
            "strategies",
            [
                StrategySpec("c_trend", "trend_fast", Style.CONSERVATIVE, 1.0, ["btc_jpy", "eth_jpy"], "4h"),
                StrategySpec("a_break", "donchian_breakout", Style.AGGRESSIVE, 1.0, ["btc_jpy"], "4h"),
            ],
        ),
        **kw,
    )
    cfg.validate()
    return cfg


def _runner(cfg: BotConfig, tmp_path) -> tuple[Runner, PaperExchange]:
    wallet = {"jpy": cfg.capital_jpy, **cfg.capital_assets}
    ex = PaperExchange(balances=wallet, source=PublicFake(), use_order_book=False, fallback_slippage_bps=0.0)
    r = Runner(cfg, ex, feed=None, store=StateStore(tmp_path, "paper"))
    r.executor._sleep = lambda s: None
    r.setup()
    return r, ex


def test_fresh_start_splits_btc_in_kind_across_sleeves(tmp_path):
    r, ex = _runner(_cfg(), tmp_path)
    sleeves = {sid: rt.sleeve for sid, rt in r.rt.items()}
    assert sum(s.qty("btc_jpy") for s in sleeves.values()) == pytest.approx(0.03)
    assert sleeves["c_trend"].qty("btc_jpy") == pytest.approx(0.015)
    for s in sleeves.values():
        assert s.cash == 0.0
        assert s.positions["btc_jpy"].avg_price == PX["btc_jpy"]  # cost basis = takeover price
        assert s.initial_capital == pytest.approx(150_000.0)
        assert s.equity(PX) == pytest.approx(s.initial_capital)
        assert s.drawdown(PX) == 0.0
    assert r.reconcile(__import__("pandas").Timestamp(NOW)) == []  # sleeves match the wallet


def test_fresh_start_mixes_cash_and_coins(tmp_path):
    r, _ = _runner(_cfg(capital_jpy=100_000.0, capital_assets={"btc": 0.01}), tmp_path)
    s = r.rt["a_break"].sleeve
    assert s.cash == pytest.approx(50_000.0)
    assert s.qty("btc_jpy") == pytest.approx(0.005)
    assert s.initial_capital == pytest.approx(100_000.0)


def test_selling_the_takeover_btc_nets_into_one_exchange_order(tmp_path):
    r, ex = _runner(_cfg(), tmp_path)
    sleeves = {sid: rt.sleeve for sid, rt in r.rt.items()}
    r.pending = [PendingOrder(sid, "btc_jpy", -s.qty("btc_jpy"), "signal") for sid, s in sleeves.items()]
    rep = r.executor.execute(r.pending, sleeves, NOW)
    assert rep.remaining == []
    assert len([o for o in ex.orders.values()]) == 1  # one netted sell, not one per sleeve
    bal = ex.get_balances()
    assert bal.get("btc", 0.0) == pytest.approx(0.0, abs=1e-12)
    assert bal["jpy"] == pytest.approx(0.03 * (PX["btc_jpy"] - 1000), rel=1e-3)
    assert sum(s.cash for s in sleeves.values()) == pytest.approx(bal["jpy"], rel=1e-9)


def test_sleeve_that_does_not_trade_the_coin_is_rejected(tmp_path):
    cfg = _cfg(capital_assets={"eth": 1.0})  # a_break trades btc only
    ex = PaperExchange(balances={"eth": 1.0}, source=PublicFake(), use_order_book=False)
    r = Runner(cfg, ex, feed=None, store=StateStore(tmp_path, "paper"))
    with pytest.raises(RuntimeError, match="a_break"):
        r.setup()


@pytest.mark.parametrize(
    "kw, msg",
    [
        ({"capital_jpy": 0.0, "capital_assets": {}}, "nothing to manage"),
        ({"capital_jpy": -1.0}, ">= 0"),
        ({"capital_assets": {"btc": -0.1}}, ">= 0"),
        ({"capital_assets": {"jpy": 1000}}, "capital_jpy"),
    ],
)
def test_capital_validation(kw, msg):
    with pytest.raises(ValueError, match=msg):
        _cfg(**kw)


def test_reset_state_archives_state_and_journals_together(tmp_path):
    from coinbot.cli import main

    state_dir = tmp_path / "state"
    cfg = tmp_path / "c.yaml"
    cfg.write_text(
        f"capital_jpy: 100000\nstate_dir: {state_dir}\nstrategies:\n"
        "  - {id: a, name: donchian_breakout, style: aggressive, symbols: [btc_jpy]}\n"
        "style_allocation: {aggressive: 1.0}\n"
    )
    store = StateStore(state_dir, "paper")
    store.save({"version": 1})
    store.append_event(NOW, "info", "x")
    store.append_equity(NOW, 1.0, {"a": 1.0})
    main(["reset-state", "--config", str(cfg), "--mode", "paper"])
    assert not store.state_path.exists() and not store.equity_path.exists() and not store.events_path.exists()
    backups = list(store.dir.glob("backup-*"))
    assert len(backups) == 1
    assert {p.name for p in backups[0].iterdir()} == {"state.json", "equity.csv", "events.jsonl"}
