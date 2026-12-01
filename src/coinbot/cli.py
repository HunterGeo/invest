"""Command line entry point: ``uv run coinbot <command> ...``.

Commands
  strategies                      list available strategies
  data      update/show           download & cache 1h candles (bitbank history)
  backtest                        run the full multi-sleeve portfolio backtest
  optimize                        grid search / walk-forward for one strategy
  paper                           run the bot with simulated fills on live prices
  live                            run the bot with REAL orders (needs API keys + --live)
  status                          show sleeves, positions, P&L from saved state
  reset-halt                      clear the kill-switch halt after you reviewed it
  reset-state                     delete saved paper/live state (positions are NOT closed)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

import pandas as pd

from coinbot.config import BotConfig, load_config

log = logging.getLogger("coinbot")


def _setup_logging(cfg: BotConfig | None, verbose: bool, mode: str | None = None) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]
    if cfg is not None and mode:
        Path(cfg.log_dir).mkdir(parents=True, exist_ok=True)
        handlers.append(RotatingFileHandler(Path(cfg.log_dir) / f"{mode}.log", maxBytes=10_000_000, backupCount=10))
    logging.basicConfig(
        level=level, handlers=handlers, format="%(asctime)s %(levelname)s %(name)s: %(message)s", force=True
    )


def _load_cfg(path: str) -> BotConfig:
    if not Path(path).exists():
        sys.exit(f"config file {path} not found. Start from config.example.yaml:  cp config.example.yaml config.yaml")
    return load_config(path)


def _cfg_symbols(cfg: BotConfig) -> list[str]:
    from coinbot.strategies.base import create_strategy

    out: list[str] = []
    for s in cfg.enabled_strategies():
        for sym in create_strategy(s.name, s.symbols, s.timeframe, s.params).symbols:
            if sym not in out:
                out.append(sym)
    return out


# ============================================================================ commands
def cmd_strategies(args: argparse.Namespace) -> None:
    from coinbot.strategies.base import load_all_strategies

    for name, cls in sorted(load_all_strategies().items()):
        doc = (cls.description or (cls.__doc__ or "").strip().splitlines()[0] if (cls.description or cls.__doc__) else "")
        print(f"{name:20s} {cls.style.value:12s} tf={cls.default_timeframe:4s} {doc}")
        print(f"{'':20s} params={json.dumps(cls.default_params)}")


def cmd_data(args: argparse.Namespace) -> None:
    from coinbot.data.store import CandleStore

    store = CandleStore(args.data_dir)
    if args.action == "update":
        for pair in args.pairs:
            print(f"updating {pair} from {args.start} ...", flush=True)
            store.update_history(pair, source="bitbank", start=args.start)
    for pair in args.pairs:
        df = store.load(pair, source="bitbank")
        if df is None or df.empty:
            print(f"{pair}: no data")
            continue
        full = pd.date_range(df.index[0], df.index[-1], freq="1h")
        print(f"{pair}: {len(df):,} bars {df.index[0]} -> {df.index[-1]}, missing hours {len(full) - len(df):,}")


def _load_backtest_frames(cfg: BotConfig, symbols: list[str], start: str | None, end: str | None, warmup_days: int):
    from coinbot.data.feed import load_backtest_data
    from coinbot.data.store import CandleStore

    store = CandleStore(cfg.data_dir)
    data_start = "2019-01-01"
    if start:
        data_start = (pd.Timestamp(start, tz="UTC") - pd.Timedelta(days=warmup_days)).strftime("%Y-%m-%d")
    return load_backtest_data(symbols, data_start, end, store)


def cmd_backtest(args: argparse.Namespace) -> None:
    from coinbot.backtest.engine import run_portfolio
    from coinbot.backtest.report import summary_table, write_html_report

    from coinbot.exchange.coincheck import default_market_rules

    cfg = _load_cfg(args.config)
    symbols = _cfg_symbols(cfg)
    frames = _load_backtest_frames(cfg, symbols, args.start, args.end, args.warmup_days)
    if args.capital:
        cfg.capital_jpy = args.capital
    elif cfg.asset_pairs():
        # coins taken over in kind -> replay history with what they are worth today
        pairs = cfg.asset_pairs().values()
        missing = [p for p in pairs if p not in frames]
        if missing:
            sys.exit(f"no cached prices for {missing}; pass --capital")
        cfg.capital_jpy = cfg.start_value({p: float(frames[p]["close"].iloc[-1]) for p in pairs})
        print(f"capital ¥{cfg.capital_jpy:,.0f} (capital_jpy + capital_assets at the latest cached price)")
    start = pd.Timestamp(args.start, tz="UTC") if args.start else None
    end = pd.Timestamp(args.end, tz="UTC") if args.end else None
    # the same per-sleeve exchange minimums the live bot applies
    mins = {s: default_market_rules(s).min_amount for s in symbols}
    res = run_portfolio(cfg, frames, start=start, end=end, min_amounts=mins)
    print(summary_table(res))
    if args.html:
        Path(args.html).parent.mkdir(parents=True, exist_ok=True)
        write_html_report(res, args.html)
        print(f"\nHTML report: {Path(args.html).resolve()}")


def cmd_optimize(args: argparse.Namespace) -> None:
    from coinbot.backtest import optimize
    from coinbot.config import CostConfig

    cfg = _load_cfg(args.config) if args.config and Path(args.config).exists() else BotConfig()
    grid = json.loads(args.grid)
    frames = _load_backtest_frames(cfg, args.symbols, args.start, args.end, args.warmup_days)
    costs = cfg.costs if args.config else CostConfig()
    kw = dict(symbols=args.symbols, timeframe=args.timeframe, objective=args.objective, costs=costs)
    if args.walk_forward:
        out = optimize.walk_forward(
            args.strategy, frames, grid, train_days=args.train_days, test_days=args.test_days, **kw
        )
        print(out if not isinstance(out, dict) else json.dumps(out, indent=1, default=str))
    else:
        start = pd.Timestamp(args.start, tz="UTC") if args.start else None
        end = pd.Timestamp(args.end, tz="UTC") if args.end else None
        df = optimize.grid_search(args.strategy, frames, grid, start=start, end=end, **kw)
        with pd.option_context("display.max_rows", 100, "display.width", 200):
            print(df.head(args.top))


def _build_runner(cfg: BotConfig, live: bool):
    from coinbot.data.feed import LiveCandleFeed
    from coinbot.data.store import CandleStore
    from coinbot.exchange.coincheck import CoincheckExchange
    from coinbot.live.notify import Notifier
    from coinbot.live.runner import Runner
    from coinbot.live.state import StateStore

    mode = "live" if live else "paper"
    store = StateStore(cfg.state_dir, mode)
    public = CoincheckExchange()
    if live:
        key, secret = os.environ.get("COINCHECK_API_KEY"), os.environ.get("COINCHECK_API_SECRET")
        if not key or not secret:
            sys.exit("COINCHECK_API_KEY / COINCHECK_API_SECRET are not set (see .env.example)")
        exchange = CoincheckExchange(api_key=key, api_secret=secret)
    else:
        from coinbot.exchange.paper import PaperExchange

        saved = store.load()
        if saved and saved.get("exchange"):
            exchange = PaperExchange.from_dict(saved["exchange"], source=public)
        else:
            wallet = {"jpy": cfg.capital_jpy, **{a: q for a, q in cfg.capital_assets.items() if q > 0}}
            exchange = PaperExchange(balances=wallet, source=public)
    feed = LiveCandleFeed(CandleStore(cfg.data_dir), public)
    return Runner(cfg, exchange, feed, store, Notifier(cfg.notify_webhook_url, prefix=f"[coinbot:{mode}]"))


def _confirm_live(cfg: BotConfig, runner, assume_yes: bool) -> None:
    bal = runner.ex.available_balances()
    print("=" * 70)
    print("LIVE TRADING with REAL money on Coincheck")
    print(f"  JPY cash managed by bot: ¥{cfg.capital_jpy:,.0f}   (account has ¥{bal.get('jpy', 0):,.0f} available)")
    for a, q in cfg.capital_assets.items():
        if q > 0:
            print(f"  {a.upper()} taken over in kind: {q:.8g}   (account has {bal.get(a, 0):.8g} available)")
    for sid, r in runner.rt.items():
        print(f"  sleeve {sid:28s} ¥{r.sleeve.initial_capital:,.0f}")
    print(f"  kill switch            : portfolio drawdown {cfg.risk.max_portfolio_drawdown:.0%}")
    print("=" * 70)
    if not runner.store.load():
        if bal.get("jpy", 0) + 1 < cfg.capital_jpy:
            sys.exit("account JPY balance is below capital_jpy; lower capital_jpy or deposit first")
        for a, q in cfg.capital_assets.items():
            if q > 0 and bal.get(a, 0) + 1e-9 < q:
                sys.exit(f"account {a.upper()} balance {bal.get(a, 0):.8g} is below capital_assets.{a} = {q:.8g}")
    if assume_yes:
        return
    if input("Type YES to start live trading: ").strip() != "YES":
        sys.exit("aborted")


def cmd_run(args: argparse.Namespace, live: bool) -> None:
    from dotenv import load_dotenv

    load_dotenv()
    cfg = _load_cfg(args.config)
    mode = "live" if live else "paper"
    if live and (cfg.mode != "live" or not args.live):
        sys.exit("live trading needs BOTH `mode: live` in the config AND the --live flag")
    cfg.mode = mode
    _setup_logging(cfg, args.verbose, mode)
    runner = _build_runner(cfg, live)
    fresh = runner.store.load() is None
    runner.setup()
    if live:
        _confirm_live(cfg, runner, args.yes)
    if fresh and not args.cold_start:
        for n in runner.warm_start(pd.Timestamp.now(tz="UTC")):
            print(n)
        runner.save()
    if args.once:
        runner.step(pd.Timestamp.now(tz="UTC"))
        print(json.dumps(runner.status(), indent=1, default=str, ensure_ascii=False))
        return
    try:
        runner.run_forever()
    except KeyboardInterrupt:
        runner.save()
        print("\nstopped; state saved")


def cmd_status(args: argparse.Namespace) -> None:
    from coinbot.live.state import StateStore

    cfg = _load_cfg(args.config)
    _setup_logging(None, False)
    store = StateStore(cfg.state_dir, args.mode)
    if not store.load():
        sys.exit(f"no saved {args.mode} state in {store.dir}")
    runner = _build_runner(cfg, live=False) if args.mode == "paper" else None
    if runner is None:
        from coinbot.data.feed import LiveCandleFeed
        from coinbot.data.store import CandleStore
        from coinbot.exchange.coincheck import CoincheckExchange
        from coinbot.live.runner import Runner

        pub = CoincheckExchange()
        runner = Runner(cfg, pub, LiveCandleFeed(CandleStore(cfg.data_dir), pub), store)
    runner.setup(fresh_ok=False)
    st = runner.status()
    print(f"{st['mode']}  total ¥{st['total_equity']:,.0f}  ({st['total_pnl_pct']:+.2%})")
    for style, v in st["by_style"].items():
        print(f"  {style:12s} ¥{v['equity']:,.0f} ({v['pnl_pct']:+.2%})")
    print()
    print(f"{'sleeve':26s} {'strategy':18s} {'tf':4s} {'equity':>12s} {'pnl':>8s} {'dd':>6s} {'trades':>6s}  positions")
    for r in st["sleeves"]:
        flag = " HALTED" if r["halted"] else (f" paused→{r['paused_until'][:16]}" if r["paused_until"] else "")
        print(
            f"{r['sleeve']:26s} {r['strategy']:18s} {r['tf']:4s} {r['equity']:12,.0f} {r['pnl_pct']:+8.2%} "
            f"{r['drawdown']:6.1%} {r['trades']:6d}  {r['positions'] or '-'} {flag}"
        )
    if st["pending"]:
        print("\npending:", st["pending"])
    events = store.read_events(limit=10)
    if events:
        print("\nrecent events:")
        for e in events:
            print(f"  {e['time'][:19]} {e['kind']:10s} {e['message']}")


def cmd_dashboard(args: argparse.Namespace) -> None:
    import webbrowser

    from coinbot.dashboard.data import DashboardData
    from coinbot.dashboard.server import serve
    from coinbot.data.feed import LiveCandleFeed
    from coinbot.data.store import CandleStore
    from coinbot.exchange.coincheck import CoincheckExchange

    cfg = _load_cfg(args.config)
    _setup_logging(None, args.verbose)
    public = CoincheckExchange()  # public market data only, no keys
    data = DashboardData(cfg, args.mode, public, LiveCandleFeed(CandleStore(cfg.data_dir), public))
    httpd = serve(data, args.host, args.port)
    url = f"http://{args.host}:{httpd.server_address[1]}/"
    print(f"coinbot dashboard ({args.mode}): {url}   Ctrl-C to stop", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()


def cmd_reset_halt(args: argparse.Namespace) -> None:
    from coinbot.live.state import StateStore
    from coinbot.portfolio.sleeve import Sleeve
    from coinbot.risk.manager import RiskManager

    cfg = _load_cfg(args.config)
    store = StateStore(cfg.state_dir, args.mode)
    st = store.load()
    if not st:
        sys.exit("no saved state")
    rm = RiskManager.from_dict(st["risk"], cfg.risk)
    sleeves = {d["sleeve_id"]: Sleeve.from_dict(d) for d in st["sleeves"]}
    rm.reset_halt(sleeves)  # peaks are rebased to current equity on the next mark
    st["risk"] = rm.to_dict()
    st["sleeves"] = [s.to_dict() for s in sleeves.values()]
    store.save(st)
    print("halt cleared; peaks will reset on the next mark")


def cmd_reset_state(args: argparse.Namespace) -> None:
    from coinbot.live.state import StateStore

    cfg = _load_cfg(args.config)
    store = StateStore(cfg.state_dir, args.mode)
    if not store.state_path.exists():
        print("nothing to reset")
        return
    if args.mode == "live" and input("This forgets all LIVE sleeve positions (coins stay in your account). Type RESET: ") != "RESET":
        sys.exit("aborted")
    # archive the state AND its journals together: a new run (possibly with other
    # sleeves) must start fresh fills/equity/events files, not append to the old ones
    backup = store.dir / f"backup-{pd.Timestamp.now(tz='UTC'):%Y%m%dT%H%M%S}"
    backup.mkdir()
    for path in (store.state_path, store.fills_path, store.equity_path, store.events_path):
        if path.exists():
            path.rename(backup / path.name)
    print(f"state and journals moved to {backup}")


# ============================================================================ parser
def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="coinbot", description="Coincheck multi-strategy trading bot")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("strategies", help="list strategies")
    s.set_defaults(fn=cmd_strategies)

    s = sub.add_parser("data", help="download/show cached candles")
    s.add_argument("action", choices=["update", "show"])
    s.add_argument("--pairs", nargs="+", default=["btc_jpy", "eth_jpy", "xrp_jpy", "sol_jpy"])
    s.add_argument("--start", default="2019-01-01")
    s.add_argument("--data-dir", default="data/cache")
    s.set_defaults(fn=cmd_data)

    s = sub.add_parser("backtest", help="portfolio backtest of the config")
    s.add_argument("--config", default="config.yaml")
    s.add_argument("--start")
    s.add_argument("--end")
    s.add_argument("--capital", type=float)
    s.add_argument("--warmup-days", type=int, default=400)
    s.add_argument("--html", default="reports/backtest.html")
    s.set_defaults(fn=cmd_backtest)

    s = sub.add_parser("optimize", help="grid search / walk-forward one strategy")
    s.add_argument("strategy")
    s.add_argument("--symbols", nargs="+", default=["btc_jpy"])
    s.add_argument("--timeframe")
    s.add_argument("--grid", required=True, help='JSON, e.g. \'{"fast":[10,20],"slow":[50,100]}\'')
    s.add_argument("--objective", default="calmar", choices=["calmar", "sharpe", "cagr"])
    s.add_argument("--start")
    s.add_argument("--end")
    s.add_argument("--warmup-days", type=int, default=400)
    s.add_argument("--walk-forward", action="store_true")
    s.add_argument("--train-days", type=int, default=720)
    s.add_argument("--test-days", type=int, default=180)
    s.add_argument("--top", type=int, default=20)
    s.add_argument("--config", default="config.yaml")
    s.set_defaults(fn=cmd_optimize)

    for name, live in (("paper", False), ("live", True)):
        s = sub.add_parser(name, help=f"run the bot ({name})")
        s.add_argument("--config", default="config.yaml")
        s.add_argument("--once", action="store_true", help="run a single step and print status")
        s.add_argument(
            "--cold-start", action="store_true",
            help="on a fresh start, begin flat and wait for new signals instead of adopting the positions "
            "the strategies would hold now (default: warm start)",
        )
        s.add_argument("-v", "--verbose", action="store_true")
        if live:
            s.add_argument("--live", action="store_true", help="required safety flag for real orders")
            s.add_argument("--yes", action="store_true", help="skip the interactive confirmation")
        s.set_defaults(fn=lambda a, live=live: cmd_run(a, live))

    s = sub.add_parser("dashboard", help="local web dashboard (read-only) for a running or stopped bot")
    s.add_argument("--config", default="config.yaml")
    s.add_argument("--mode", choices=["paper", "live"], default="paper")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8787)
    s.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    s.add_argument("-v", "--verbose", action="store_true")
    s.set_defaults(fn=cmd_dashboard)

    for name, fn in (("status", cmd_status), ("reset-halt", cmd_reset_halt), ("reset-state", cmd_reset_state)):
        s = sub.add_parser(name)
        s.add_argument("--config", default="config.yaml")
        s.add_argument("--mode", choices=["paper", "live"], default="paper")
        s.set_defaults(fn=fn)

    args = p.parse_args(argv)
    if args.cmd not in ("paper", "live"):
        _setup_logging(None, getattr(args, "verbose", False))
    args.fn(args)


if __name__ == "__main__":
    main()
