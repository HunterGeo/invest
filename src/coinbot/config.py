"""Bot configuration (YAML) -> typed dataclasses.

Secrets (API key/secret) are NEVER in the YAML; they come from environment variables
``COINCHECK_API_KEY`` / ``COINCHECK_API_SECRET`` (optionally via a ``.env`` file).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from coinbot.core.types import Style


@dataclass
class RiskConfig:
    # Portfolio kill switch: if total equity falls this far below its peak, flatten
    # everything and halt until a human runs `coinbot reset-halt`.
    max_portfolio_drawdown: float = 0.30
    # Per-sleeve circuit breakers: pause a sleeve (flatten, no new entries) for
    # `sleeve_pause_hours` when its drawdown from peak exceeds the limit for its style.
    conservative_sleeve_max_drawdown: float = 0.15
    aggressive_sleeve_max_drawdown: float = 0.45
    sleeve_pause_hours: float = 72.0
    # After a pause, the sleeve's peak is reset to current equity so it can trade again.
    # Daily loss limit on the whole portfolio (fraction of equity at UTC day start):
    # no NEW buys for the rest of the UTC day once hit (exits/stops still allowed).
    daily_loss_limit: float = 0.08
    # Max fraction of total bot capital held in any one coin across all sleeves.
    max_symbol_exposure: float = 1.0
    # Live-order sanity checks.
    max_order_jpy: float = 500_000.0
    max_price_deviation: float = 0.02  # refuse limit prices further than this from ticker


@dataclass
class ExecutionConfig:
    order_type: str = "limit"  # "limit" (marketable limit w/ offset) or "market"
    limit_offset_bps: float = 10.0  # how far through the touch a marketable limit goes
    order_timeout_seconds: float = 60.0  # cancel & retry unfilled remainder after this
    min_rebalance_weight: float = 0.05  # ignore target changes smaller than this


@dataclass
class CostConfig:
    """Backtest cost model. Fees as fractions; slippage in basis points per side."""

    taker_fee: float = 0.0
    maker_fee: float = 0.0
    slippage_bps: float = 5.0
    per_symbol_taker_fee: dict[str, float] = field(default_factory=dict)

    def fee_for(self, symbol: str) -> float:
        return self.per_symbol_taker_fee.get(symbol, self.taker_fee)


@dataclass
class StrategySpec:
    id: str  # unique sleeve id, e.g. "cons_trend_btc"
    name: str  # strategy registry name, e.g. "trend_ma"
    style: Style
    weight: float = 1.0  # relative weight within its style bucket
    symbols: list[str] | None = None
    timeframe: str | None = None
    params: dict[str, Any] = field(default_factory=dict)
    enabled: bool = True


@dataclass
class BotConfig:
    mode: str = "paper"  # paper | live
    exchange: str = "coincheck"
    capital_jpy: float = 300_000.0  # JPY cash the bot manages (rest of account untouched)
    # Coins the bot takes over *in kind* on a fresh start, e.g. {"btc": 0.0315}. They are
    # split across sleeves like the cash; each sleeve then trades from there (selling what
    # its strategy does not want). Total capital = capital_jpy + value of these coins.
    capital_assets: dict[str, float] = field(default_factory=dict)
    poll_seconds: float = 20.0
    style_allocation: dict[str, float] = field(
        default_factory=lambda: {"conservative": 0.5, "aggressive": 0.5}
    )
    risk: RiskConfig = field(default_factory=RiskConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    strategies: list[StrategySpec] = field(default_factory=list)
    state_dir: str = "state"
    data_dir: str = "data/cache"
    log_dir: str = "logs"
    notify_webhook_url: str | None = None  # optional Slack/Discord-compatible webhook

    # ------------------------------------------------------------------ helpers
    def enabled_strategies(self) -> list[StrategySpec]:
        return [s for s in self.strategies if s.enabled]

    def sleeve_shares(self) -> dict[str, float]:
        """Fraction of the bot's capital per sleeve: style share x (weight / weights in style)."""
        out: dict[str, float] = {}
        specs = self.enabled_strategies()
        for style in Style:
            members = [s for s in specs if s.style == style]
            wsum = sum(s.weight for s in members)
            share = float(self.style_allocation.get(style.value, 0.0))
            for s in members:
                out[s.id] = share * (s.weight / wsum if wsum > 0 else 0.0)
        return out

    def sleeve_capitals(self, total: float | None = None) -> dict[str, float]:
        """Split capital (default: ``capital_jpy``) across sleeves by :meth:`sleeve_shares`."""
        total = self.capital_jpy if total is None else total
        return {sid: total * f for sid, f in self.sleeve_shares().items()}

    def asset_pairs(self) -> dict[str, str]:
        """capital_assets currency -> its JPY pair, e.g. {"btc": "btc_jpy"}."""
        return {a: f"{a}_jpy" for a, q in self.capital_assets.items() if q > 0}

    def start_value(self, prices: dict[str, float]) -> float:
        """JPY value of everything the bot manages at ``prices`` (pair -> price)."""
        total = float(self.capital_jpy)
        for a, pair in self.asset_pairs().items():
            total += float(self.capital_assets[a]) * float(prices[pair])
        return total

    def validate(self) -> None:
        if self.mode not in ("paper", "live"):
            raise ValueError("mode must be 'paper' or 'live'")
        ids = [s.id for s in self.strategies]
        if len(ids) != len(set(ids)):
            raise ValueError("strategy ids must be unique")
        alloc = sum(float(v) for v in self.style_allocation.values())
        if alloc > 1.0 + 1e-9:
            raise ValueError(f"style_allocation sums to {alloc} > 1")
        for style in Style:
            share = float(self.style_allocation.get(style.value, 0.0))
            if share > 0 and not any(s.style == style for s in self.enabled_strategies()):
                raise ValueError(f"style {style.value} has allocation {share} but no enabled strategies")
        self.capital_assets = {str(k).lower(): float(v) for k, v in (self.capital_assets or {}).items()}
        if self.capital_jpy < 0 or any(v < 0 for v in self.capital_assets.values()):
            raise ValueError("capital_jpy and capital_assets must be >= 0")
        if self.capital_jpy <= 0 and not any(v > 0 for v in self.capital_assets.values()):
            raise ValueError("nothing to manage: set capital_jpy > 0 and/or capital_assets")
        if "jpy" in self.capital_assets:
            raise ValueError("put JPY in capital_jpy, not capital_assets")


def _build(cls, data: dict[str, Any] | None):
    data = dict(data or {})
    known = cls.__dataclass_fields__.keys()
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(f"{cls.__name__}: unknown keys {sorted(unknown)}")
    return cls(**data)


def config_from_dict(raw: dict[str, Any]) -> BotConfig:
    raw = dict(raw)
    risk = _build(RiskConfig, raw.pop("risk", None))
    execution = _build(ExecutionConfig, raw.pop("execution", None))
    costs = _build(CostConfig, raw.pop("costs", None))
    specs = []
    for s in raw.pop("strategies", []) or []:
        s = dict(s)
        s["style"] = Style(s["style"])
        specs.append(_build(StrategySpec, s))
    cfg = _build(BotConfig, raw)
    cfg.risk, cfg.execution, cfg.costs, cfg.strategies = risk, execution, costs, specs
    cfg.validate()
    return cfg


def load_config(path: str | Path) -> BotConfig:
    with open(path, encoding="utf-8") as f:
        return config_from_dict(yaml.safe_load(f) or {})
