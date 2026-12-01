"""Data behind ``coinbot dashboard``: read-only views of a running (or stopped) bot.

Everything here only READS: the bot's state/journals in ``state/<mode>/``, the local
candle cache, and Coincheck's public ticker. It never places orders and needs no keys,
so the dashboard can run next to the bot (or without it) at any time.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable

import numpy as np
import pandas as pd

from coinbot.config import BotConfig
from coinbot.core.timeframes import drop_unclosed, resample_ohlcv, tf_delta
from coinbot.live.state import StateStore
from coinbot.portfolio.sleeve import Sleeve
from coinbot.strategies.base import Strategy, create_strategy

OHLCV = {"open", "high", "low", "close", "volume"}

# Short Chinese explanations shown next to each strategy (keyed by registry name).
STRATEGY_INFO: dict[str, str] = {
    "trend_fast": "4 种速度（5–40 天）的趋势信号取平均，按波动率控制仓位，宽幅追踪止损。价格创新高时逐步加仓，趋势转弱时减仓。",
    "trend_slow": "和 trend_fast 同样的逻辑，但更慢（15–120 天），只做大趋势。",
    "dip_buy": "只在上升趋势中（价格高于上升的 100 日均线）分批买入深度回调，回到均线卖出。",
    "donchian_breakout": "价格突破最近 30 根 K 线的最高点时买入（先半仓，走出一段后加满），7×ATR 吊灯止损，跌破 20 根低点卖出。",
    "vol_breakout": "日本时间每天开盘后，价格突破「开盘价 + 0.8 × 前一天振幅」时买入；收盘强势则持有过夜，否则当天卖出。",
    "momentum_rotation": "每 {rebalance_bars} 根 {tf} K 线在 {coins} 中比较最近 {lookback} 根 K 线的涨幅，持有最强的 {top_k} 个；"
    "BTC 跌破 {regime_n} 根 K 线均线时全部卖出、持有日元。",
    "momentum_burst": "（测试未通过，未启用）某个币在几小时内涨幅异常大时买入，动量消退、持有超时或跌破追踪止损时卖出。",
    "panic_rebound": "（测试未通过，未启用）某个币在几小时内异常急跌时买入，反弹、持有超时或止损时卖出。",
}


def strategy_info(st: Strategy) -> str:
    text = STRATEGY_INFO.get(st.name, st.description)
    coins = "/".join(s.split("_")[0].upper() for s in st.symbols)
    try:
        return text.format(tf=st.timeframe, coins=coins, **st.params)
    except (KeyError, IndexError, ValueError):
        return text

# Readable names for the indicator columns strategies compute in ``prepare``.
INDICATOR_LABELS: dict[str, str] = {
    "te_frac": "趋势强度（4 种速度中看多的比例，0–1）",
    "te_s0": "最快速度信号（1=看多）",
    "te_s1": "第 2 档速度信号",
    "te_s2": "第 3 档速度信号",
    "te_s3": "最慢速度信号",
    "te_vol": "年化波动率",
    "te_atr": "ATR（平均真实波幅）",
    "te_hh": "近期最高价（突破参考线）",
    "dc_upper": "通道上轨（突破即买入）",
    "dc_lower": "通道下轨（跌破即卖出）",
    "trend": "趋势均线 EMA",
    "atr": "ATR（平均真实波幅）",
    "adx": "ADX 趋势强度",
    "rvol": "相对波动率",
    "sess_open": "日内开盘价（日本时间 9:00）",
    "sess_high": "日内最高价",
    "sess_low": "日内最低价",
    "prev_range": "前一天振幅",
    "trend_ok": "趋势过滤（1=允许买入）",
    "sess_id": "交易日编号",
    "sess_last": "是否为当日最后一根 K 线",
    "score": "动量得分",
    "sma": "均线（趋势过滤）",
    "mkt_ok": "BTC 在 100 日均线上方（1=是，0=全部空仓）",
}

# How much history a sleeve chart shows by default, per strategy timeframe.
DEFAULT_DAYS = {"1h": 21, "4h": 120, "1d": 540}


def _num(x: Any, nd: int | None = None) -> float | None:
    """JSON-safe float (NaN/inf -> None)."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return round(v, nd) if nd is not None else v


def _epoch(ts: Any) -> int:
    return int(pd.Timestamp(ts).timestamp())


class _TTLCache:
    def __init__(self) -> None:
        self._d: dict[Any, tuple[float, Any]] = {}
        self._lock = threading.Lock()

    def get(self, key: Any, ttl: float, make: Callable[[], Any]) -> Any:
        now = time.monotonic()
        with self._lock:
            hit = self._d.get(key)
            if hit and now - hit[0] < ttl:
                return hit[1]
        val = make()
        with self._lock:
            self._d[key] = (time.monotonic(), val)
        return val


class DashboardData:
    """Assemble JSON-ready dicts for the dashboard API."""

    def __init__(self, cfg: BotConfig, mode: str, public: Any, feed: Any, clock: Callable[[], pd.Timestamp] | None = None):
        self.cfg = cfg
        self.mode = mode
        self.store = StateStore(cfg.state_dir, mode)
        self.public = public  # exchange with public market data (no keys)
        self.feed = feed  # LiveCandleFeed-like: refresh(pair, now) -> closed 1h bars
        self.clock = clock or (lambda: pd.Timestamp.now(tz="UTC"))
        self.cache = _TTLCache()
        self.specs = {s.id: s for s in cfg.enabled_strategies()}
        self._feed_lock = threading.Lock()

    # ================================================================== helpers
    def symbols(self) -> list[str]:
        out: list[str] = []
        for spec in self.specs.values():
            for s in self._strategy(spec.id).symbols:
                if s not in out:
                    out.append(s)
        return out

    def _strategy(self, sid: str) -> Strategy:
        spec = self.specs[sid]
        return create_strategy(spec.name, spec.symbols, spec.timeframe, spec.params)

    def _state(self) -> dict[str, Any] | None:
        return self.store.load()

    def tickers(self) -> dict[str, dict[str, float]]:
        def make():
            out = {}
            for s in self.symbols():
                try:
                    t = self.public.get_ticker(s)
                    out[s] = {"last": t.last, "bid": t.bid, "ask": t.ask}
                except Exception:  # noqa: BLE001 - show what we can
                    continue
            return out

        return self.cache.get("tickers", 15, make)

    def base(self, pair: str) -> pd.DataFrame:
        """Closed 1h bars for ``pair`` (cache + Coincheck's latest), cached for a minute."""
        def make() -> pd.DataFrame:
            with self._feed_lock:  # the feed may write the candle cache; one refresh at a time
                return self.feed.refresh(pair, self.clock())

        return self.cache.get(("base", pair), 60, make)

    # ================================================================== overview
    def overview(self) -> dict[str, Any]:
        now = self.clock()
        tick = self.tickers()
        prices = {s: v["last"] for s, v in tick.items()}
        st = self._state()
        out: dict[str, Any] = {
            "mode": self.mode,
            "now": now.isoformat(),
            "market": self.market(prices),
            "has_state": st is not None,
            "configured": [
                {"id": sid, "strategy": spec.name, "style": spec.style.value,
                 "timeframe": self._strategy(sid).timeframe, "symbols": list(self._strategy(sid).symbols)}
                for sid, spec in self.specs.items()
            ],
        }
        if st is None:
            return out
        saved_at = pd.Timestamp(st.get("saved_at")) if st.get("saved_at") else None
        age = (now - saved_at).total_seconds() if saved_at is not None else None
        out["bot"] = {
            "saved_at": saved_at.isoformat() if saved_at is not None else None,
            "age_seconds": _num(age, 0),
            # the bot saves every poll (default 20s); a minute of silence means it is not running
            "running": age is not None and age < max(90.0, 4 * self.cfg.poll_seconds),
        }
        sleeves = {d["sleeve_id"]: Sleeve.from_dict(d) for d in st.get("sleeves", [])}
        signals = st.get("last_signals") or {}
        rows = []
        for sid, sl in sleeves.items():
            spec = self.specs.get(sid)
            eq = sl.equity(prices)
            positions = {}
            for sym, pos in sl.positions.items():
                if pos.is_open:
                    px = prices.get(sym, pos.avg_price)
                    positions[sym] = {
                        "qty": _num(pos.qty, 8),
                        "value": _num(pos.qty * px, 0),
                        "avg_price": _num(pos.avg_price, 3),
                        "pnl_pct": _num(px / pos.avg_price - 1.0, 5) if pos.avg_price > 0 else None,
                        "bars_held": pos.bars_held,
                    }
            rows.append(
                {
                    "id": sid,
                    "strategy": spec.name if spec else None,
                    "info": strategy_info(self._strategy(sid)) if spec else "",
                    "style": sl.style.value,
                    "timeframe": spec.timeframe if spec else None,
                    "symbols": sl.symbols,
                    "capital": _num(sl.initial_capital, 0),
                    "equity": _num(eq, 0),
                    "cash": _num(sl.cash, 0),
                    "pnl_pct": _num(eq / sl.initial_capital - 1.0, 5) if sl.initial_capital else None,
                    "drawdown": _num(sl.drawdown(prices), 5),
                    "positions": positions,
                    "stops": {s: _num(v, 3) for s, v in sl.stops.items()},
                    "trades": sl.stats.trades,
                    "stops_hit": sl.stats.stops_hit,
                    "realized_pnl": _num(sl.stats.realized_pnl, 0),
                    "paused_until": sl.paused_until.isoformat() if sl.paused_until is not None else None,
                    "halted": sl.halted,
                    "last_bar": sl.last_bar_time.isoformat() if sl.last_bar_time is not None else None,
                    "signal": signals.get(sid),
                }
            )
        total = sum(r["equity"] or 0 for r in rows)
        cap = sum(r["capital"] or 0 for r in rows)
        styles = {}
        for style in ("conservative", "aggressive"):
            e = sum(r["equity"] or 0 for r in rows if r["style"] == style)
            c = sum(r["capital"] or 0 for r in rows if r["style"] == style)
            styles[style] = {"equity": _num(e, 0), "capital": _num(c, 0), "pnl_pct": _num(e / c - 1.0, 5) if c else None}
        held: dict[str, float] = {"jpy": sum(max(0.0, s.cash) for s in sleeves.values())}
        for s in sleeves.values():
            for sym, pos in s.positions.items():
                if pos.is_open:
                    held[sym] = held.get(sym, 0.0) + pos.qty
        risk = st.get("risk") or {}
        peak = _num(risk.get("portfolio_peak"))
        out.update(
            total={
                "equity": _num(total, 0),
                "capital": _num(cap, 0),
                "pnl_pct": _num(total / cap - 1.0, 5) if cap else None,
                "peak": peak,
                "drawdown": _num(max(0.0, 1.0 - total / peak), 5) if peak else None,
                "kill_switch": self.cfg.risk.max_portfolio_drawdown,
                "halted": bool(risk.get("killed", False)),
                "daily_limit_hit": risk.get("daily_limit_day") is not None and risk.get("daily_limit_day") == risk.get("day"),
                "holdings": {k: _num(v, 8) for k, v in held.items()},
            },
            styles=styles,
            sleeves=rows,
            pending=st.get("pending", []),
            risk_limits={
                "conservative": self.cfg.risk.conservative_sleeve_max_drawdown,
                "aggressive": self.cfg.risk.aggressive_sleeve_max_drawdown,
            },
            fills=list(reversed(self.store.read_fills(limit=50))),
            events=list(reversed(self.store.read_events(limit=30))),
        )
        return out

    def market(self, prices: dict[str, float]) -> list[dict[str, Any]]:
        rows = []
        for sym in self.symbols():
            try:
                df = self.base(sym)
            except Exception:  # noqa: BLE001
                df = None
            last = prices.get(sym)
            row: dict[str, Any] = {"symbol": sym, "price": _num(last)}
            if df is not None and len(df):
                c = df["close"]
                px = last if last else float(c.iloc[-1])
                row["price"] = _num(px)
                row["chg_24h"] = _num(px / c.iloc[-24] - 1.0, 5) if len(c) >= 24 else None
                row["chg_7d"] = _num(px / c.iloc[-168] - 1.0, 5) if len(c) >= 168 else None
                daily = resample_ohlcv(df, "1d")["close"]
                if len(daily) >= 100:
                    ma = float(daily.iloc[-100:].mean())
                    row["ma100d"] = _num(ma)
                    row["vs_ma100d"] = _num(px / ma - 1.0, 5)
                spark = c.iloc[-168:]
                row["spark"] = [_num(v) for v in spark.to_numpy()]
            rows.append(row)
        return rows

    # ================================================================== equity
    def equity(self, max_points: int = 2000) -> dict[str, Any]:
        p = self.store.equity_path
        if not p.exists():
            return {"columns": [], "rows": []}
        df = pd.read_csv(p)
        if df.empty:
            return {"columns": list(df.columns), "rows": []}
        df["time"] = pd.to_datetime(df["time"], utc=True, format="ISO8601")
        if len(df) > max_points:
            step = math.ceil(len(df) / max_points)
            df = pd.concat([df.iloc[::step], df.iloc[[-1]]]).drop_duplicates("time")
        cols = [c for c in df.columns if c != "time"]
        rows = [[_epoch(t), *[_num(v, 0) for v in vals]] for t, vals in zip(df["time"], df[cols].to_numpy())]
        return {"columns": cols, "rows": rows}

    # ================================================================== one sleeve
    def sleeve(self, sid: str, symbol: str | None = None, days: int | None = None) -> dict[str, Any]:
        if sid not in self.specs:
            raise KeyError(f"unknown sleeve {sid!r}")
        st = self._strategy(sid)
        tf = st.timeframe
        symbol = symbol or st.symbols[0]
        if symbol not in st.symbols:
            raise KeyError(f"{sid} does not trade {symbol}")
        days = int(days or DEFAULT_DAYS.get(tf, 120))
        days = max(2, min(days, 3000))
        now = self.clock()
        start = now - pd.Timedelta(days=days)

        base = {s: self.base(s) for s in st.symbols}
        frames = {s: drop_unclosed(resample_ohlcv(df, tf), tf, now) for s, df in base.items()}
        prepared = st.prepare({s: df.copy() for s, df in frames.items()})
        df = prepared[symbol]
        win = df[df.index >= start]

        candles = [
            [_epoch(t), _num(o), _num(h), _num(lo), _num(c)]
            for t, o, h, lo, c in zip(win.index, win["open"], win["high"], win["low"], win["close"])
        ]
        overlays, values = self._indicators(win)

        replay = self.cache.get(
            ("replay", sid, days, frames[symbol].index[-1] if len(frames[symbol]) else None),
            600,
            lambda: self._replay(sid, base, start),
        )
        state = self._state() or {}
        sl_d = next((d for d in state.get("sleeves", []) if d["sleeve_id"] == sid), None)
        stop = None
        position = None
        if sl_d is not None:
            sl = Sleeve.from_dict(sl_d)
            stop = _num(sl.stops.get(symbol))
            pos = sl.positions.get(symbol)
            if pos is not None and pos.is_open:
                position = {"qty": _num(pos.qty, 8), "avg_price": _num(pos.avg_price, 3)}
        paper_fills = [
            {
                "time": _epoch(f["time"]),
                "side": f["side"],
                "amount": _num(f["amount"], 8),
                "price": _num(f["price"], 3),
                "reason": f.get("reason", ""),
            }
            for f in self.store.read_fills()
            if f.get("sleeve") == sid and f.get("symbol") == symbol and pd.Timestamp(f["time"]) >= start
        ]
        paper_eq = self._paper_equity(sid)
        return {
            "id": sid,
            "strategy": st.name,
            "info": strategy_info(st),
            "timeframe": tf,
            "bar_seconds": int(tf_delta(tf).total_seconds()),
            "symbols": list(st.symbols),
            "symbol": symbol,
            "days": days,
            "candles": candles,
            "overlays": overlays,
            "indicator_values": values,
            "labels": {k: INDICATOR_LABELS.get(k, k) for k in values},
            "last_bar": win.index[-1].isoformat() if len(win) else None,
            "replay": {
                "fills": [f for f in replay["fills"] if f["symbol"] == symbol],
                "equity": replay["equity"],
                "metrics": replay["metrics"],
                "capital": replay["capital"],
            },
            "paper": {"fills": paper_fills, "equity": paper_eq, "position": position, "stop": stop},
            "signal": (state.get("last_signals") or {}).get(sid),
        }

    def _indicators(self, win: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, float | None]]:
        """Price-scale indicator columns become chart overlays; every numeric indicator's
        latest value goes into a table."""
        overlays = []
        values: dict[str, float | None] = {}
        if win.empty:
            return overlays, values
        close = win["close"].to_numpy(dtype=float)
        for col in win.columns:
            if col in OHLCV or not np.issubdtype(win[col].dtype, np.number):
                continue
            v = win[col].to_numpy(dtype=float)
            last = v[~np.isnan(v)]
            values[col] = _num(last[-1], 6) if len(last) else None
            ok = ~np.isnan(v) & (close > 0)
            if ok.sum() < max(3, 0.3 * len(v)):
                continue
            ratio = float(np.median(v[ok] / close[ok]))
            if 0.75 <= ratio <= 1.33 and float(np.nanstd(v)) > 0:
                overlays.append(
                    {"name": col, "points": [[_epoch(t), _num(x)] for t, x in zip(win.index, v) if not math.isnan(x)]}
                )
        return overlays, values

    def _replay(self, sid: str, base: dict[str, pd.DataFrame], start: pd.Timestamp) -> dict[str, Any]:
        """What the strategy would have done over the window (same engine as warm start)."""
        from coinbot.backtest.engine import run_single
        from coinbot.exchange.coincheck import default_market_rules

        st = self._strategy(sid)
        shares = self.cfg.sleeve_shares()
        state = self._state() or {}
        cap = next(
            (float(d["initial_capital"]) for d in state.get("sleeves", []) if d["sleeve_id"] == sid),
            None,
        )
        if cap is None:
            cap = max(1.0, self.cfg.capital_jpy) * shares.get(sid, 1.0)
        res = run_single(
            st, base, capital=cap, costs=self.cfg.costs, start=start, execution=self.cfg.execution,
            min_amounts={s: default_market_rules(s).min_amount for s in st.symbols}, sleeve_id=sid,
        )
        r = res.sleeves[sid]
        eq = r.equity
        if len(eq) > 1500:
            step = math.ceil(len(eq) / 1500)
            eq = pd.concat([eq.iloc[::step], eq.iloc[[-1]]])
            eq = eq[~eq.index.duplicated(keep="last")]
        bar = tf_delta(st.timeframe)
        fills = []
        for f in r.fills:
            t = pd.Timestamp(f.time)
            fills.append(
                {
                    # fills happen at the open of the bar after the signal; mark the bar they fall in
                    "time": _epoch(t.floor(bar) if st.timeframe != "1d" else t.floor("1D")),
                    "exact_time": _epoch(t),
                    "symbol": f.symbol,
                    "side": f.side.value,
                    "amount": _num(f.amount, 8),
                    "price": _num(f.price, 3),
                    "reason": f.reason,
                    "note": getattr(f, "note", ""),
                }
            )
        m = r.metrics
        return {
            "capital": _num(cap, 0),
            "fills": fills,
            "equity": [[_epoch(t), _num(v, 0)] for t, v in eq.items()],
            "metrics": {
                "total_return": _num(m.get("total_return"), 5),
                "max_drawdown": _num(m.get("max_drawdown"), 5),
                "fills": len(r.fills),
                "win_rate": _num(m.get("win_rate"), 4),
            },
        }

    def _paper_equity(self, sid: str) -> list[list[float | None]]:
        p = self.store.equity_path
        if not p.exists():
            return []
        df = pd.read_csv(p)
        if sid not in df.columns or df.empty:
            return []
        df["time"] = pd.to_datetime(df["time"], utc=True, format="ISO8601")
        if len(df) > 1500:
            step = math.ceil(len(df) / 1500)
            df = pd.concat([df.iloc[::step], df.iloc[[-1]]]).drop_duplicates("time")
        return [[_epoch(t), _num(v, 0)] for t, v in zip(df["time"], df[sid])]
