"""Portfolio risk manager shared by the backtester and the live runner.

It knows nothing about how prices are obtained or orders executed: the caller marks the
sleeves at current prices (:meth:`RiskManager.on_mark`), acts on the returned
:class:`RiskAction` list, and passes every batch of intended trades through
:meth:`RiskManager.filter_deltas` before sending it. All persistent state is
JSON-serialisable (:meth:`to_dict` / :meth:`from_dict`); per-sleeve flags live on the
:class:`~coinbot.portfolio.sleeve.Sleeve` itself (``peak_equity``, ``paused_until``,
``halted``) and are persisted with the sleeves.

Rules (limits come from :class:`~coinbot.config.RiskConfig`; a limit <= 0 or >= 1
disables that rule):

- **Sleeve circuit breaker**: when a sleeve's equity is more than
  ``<style>_sleeve_max_drawdown`` below its peak, emit ``PAUSE_SLEEVE`` with
  ``until = now + sleeve_pause_hours``. The caller must flatten that sleeve; buys are
  blocked until ``until``. On the first mark at/after ``until`` the pause is cleared, the
  sleeve's peak is reset to its current equity and ``RESUME_SLEEVE`` is emitted.
- **Kill switch**: when total equity (sum of sleeves) is more than
  ``max_portfolio_drawdown`` below the portfolio peak, emit ``KILL_SWITCH``, set
  ``halted=True`` on every sleeve and block all buys until :meth:`reset_halt`.
- **Daily loss limit**: when total equity is more than ``daily_loss_limit`` below the
  equity at the first mark of the current UTC day, emit ``DAILY_LIMIT`` and block buys
  for the rest of that UTC day.
- **Symbol exposure** (optional, when ``max_symbol_exposure`` in (0, 1) and the caller
  passes ``prices``/``sleeves`` to :meth:`filter_deltas`): buys are scaled down so the
  JPY value of one coin across all sleeves (+ already-queued buys) stays within
  ``max_symbol_exposure`` x total equity.

Sells are never blocked.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any

import pandas as pd

from coinbot.config import RiskConfig
from coinbot.core.types import Side, Style
from coinbot.portfolio.sleeve import EPS, Sleeve

NS_PER_DAY = 86_400 * 1_000_000_000


class RiskActionType(str, Enum):
    PAUSE_SLEEVE = "pause_sleeve"
    RESUME_SLEEVE = "resume_sleeve"
    KILL_SWITCH = "kill_switch"
    DAILY_LIMIT = "daily_limit"


@dataclass
class RiskAction:
    type: RiskActionType
    time: pd.Timestamp
    sleeve_id: str | None = None
    until: pd.Timestamp | None = None
    value: float = math.nan  # measured drawdown / loss (fraction)
    limit: float = math.nan
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type.value,
            "time": self.time.isoformat(),
            "sleeve_id": self.sleeve_id,
            "until": self.until.isoformat() if self.until is not None else None,
            "value": None if math.isnan(self.value) else self.value,
            "limit": None if math.isnan(self.limit) else self.limit,
            "message": self.message,
        }

    def __str__(self) -> str:
        return f"{self.time:%Y-%m-%d %H:%M} UTC {self.message}"


def no_limits_config() -> RiskConfig:
    """A RiskConfig with every rule disabled (for single-strategy research runs)."""
    return RiskConfig(
        max_portfolio_drawdown=0.0,
        conservative_sleeve_max_drawdown=0.0,
        aggressive_sleeve_max_drawdown=0.0,
        daily_loss_limit=0.0,
        max_symbol_exposure=1.0,
    )


def _active(limit: float | None) -> bool:
    return limit is not None and 0.0 < float(limit) < 1.0


def _ts(now: Any) -> pd.Timestamp:
    t = now if isinstance(now, pd.Timestamp) else pd.Timestamp(now)
    if t.tzinfo is None:
        t = t.tz_localize("UTC")
    return t


def _day(now: pd.Timestamp) -> int:
    return int(now.value // NS_PER_DAY)


def _day_str(day: int | None) -> str | None:
    if day is None:
        return None
    return pd.Timestamp(day * NS_PER_DAY, tz="UTC").date().isoformat()


def _parse_day(s: str | None) -> int | None:
    if not s:
        return None
    return _day(pd.Timestamp(s, tz="UTC"))


class RiskManager:
    def __init__(self, cfg: RiskConfig | None = None) -> None:
        self.cfg = cfg or RiskConfig()
        # persistent state
        self.portfolio_peak: float | None = None
        self.day: int | None = None  # UTC day number (days since epoch) of the last mark
        self.day_start_equity: float | None = None
        self.daily_limit_day: int | None = None
        self.killed: bool = False
        self.killed_at: pd.Timestamp | None = None
        self.rebase_pending: bool = False
        # transient: results of the last mark (handy for callers; not persisted)
        self.last_equity: dict[str, float] = {}
        self.last_total: float = math.nan
        self.last_mark_time: pd.Timestamp | None = None

    # ------------------------------------------------------------------ limits
    def sleeve_limit(self, sleeve: Sleeve) -> float:
        if sleeve.style == Style.AGGRESSIVE:
            return float(self.cfg.aggressive_sleeve_max_drawdown)
        return float(self.cfg.conservative_sleeve_max_drawdown)

    @property
    def exposure_check_enabled(self) -> bool:
        return _active(self.cfg.max_symbol_exposure)

    # ------------------------------------------------------------------ marking
    def on_mark(
        self, sleeves: dict[str, Sleeve], prices: dict[str, float], now: Any
    ) -> list[RiskAction]:
        """Mark every sleeve at ``prices`` (updating sleeve peaks), update the portfolio
        peak and UTC-day start equity, and return the actions the caller must apply."""
        now = _ts(now)
        actions: list[RiskAction] = []
        eqs: dict[str, float] = {}
        total = 0.0
        for sid, sl in sleeves.items():
            e = sl.mark(prices)
            eqs[sid] = e
            total += e
        self.last_equity = eqs
        self.last_total = total
        self.last_mark_time = now

        if self.rebase_pending:
            self._rebase(sleeves, eqs, total)

        day = _day(now)
        if self.day != day:
            self.day = day
            self.day_start_equity = total
        if self.portfolio_peak is None or total > self.portfolio_peak:
            self.portfolio_peak = total

        if self.killed:
            return actions

        # resume sleeves whose pause expired
        for sid, sl in sleeves.items():
            if sl.paused_until is not None and not sl.halted and now >= sl.paused_until:
                sl.paused_until = None
                sl.peak_equity = eqs[sid]
                actions.append(
                    RiskAction(
                        RiskActionType.RESUME_SLEEVE,
                        now,
                        sleeve_id=sid,
                        message=f"RESUME {sid}: pause over, peak reset to {eqs[sid]:,.0f} JPY",
                    )
                )

        # portfolio kill switch
        lim = self.cfg.max_portfolio_drawdown
        if _active(lim) and self.portfolio_peak and self.portfolio_peak > EPS:
            dd = 1.0 - total / self.portfolio_peak
            if dd > lim:
                self.killed = True
                self.killed_at = now
                for sl in sleeves.values():
                    sl.halted = True
                actions.append(
                    RiskAction(
                        RiskActionType.KILL_SWITCH,
                        now,
                        value=dd,
                        limit=float(lim),
                        message=(
                            f"KILL SWITCH: portfolio drawdown {dd:.1%} > {lim:.1%} "
                            f"(equity {total:,.0f} vs peak {self.portfolio_peak:,.0f}); "
                            "all sleeves flattened and halted until manual reset"
                        ),
                    )
                )
                return actions

        # per-sleeve circuit breakers
        for sid, sl in sleeves.items():
            if sl.halted or (sl.paused_until is not None and now < sl.paused_until):
                continue
            lim = self.sleeve_limit(sl)
            if not _active(lim) or sl.peak_equity <= EPS:
                continue
            dd = 1.0 - eqs[sid] / sl.peak_equity
            if dd > lim:
                until = now + pd.Timedelta(hours=float(self.cfg.sleeve_pause_hours))
                sl.paused_until = until
                actions.append(
                    RiskAction(
                        RiskActionType.PAUSE_SLEEVE,
                        now,
                        sleeve_id=sid,
                        until=until,
                        value=dd,
                        limit=lim,
                        message=(
                            f"PAUSE {sid} ({sl.style.value}): drawdown {dd:.1%} > {lim:.1%}; "
                            f"flattened, no buys until {until:%Y-%m-%d %H:%M} UTC"
                        ),
                    )
                )

        # daily loss limit
        lim = self.cfg.daily_loss_limit
        if (
            _active(lim)
            and self.daily_limit_day != day
            and self.day_start_equity is not None
            and self.day_start_equity > EPS
        ):
            loss = 1.0 - total / self.day_start_equity
            if loss > lim:
                self.daily_limit_day = day
                actions.append(
                    RiskAction(
                        RiskActionType.DAILY_LIMIT,
                        now,
                        value=loss,
                        limit=float(lim),
                        message=(
                            f"DAILY LIMIT: portfolio down {loss:.1%} since UTC day start "
                            f"(> {lim:.1%}); no new buys until {_day_str(day + 1)} 00:00 UTC"
                        ),
                    )
                )
        return actions

    # ------------------------------------------------------------------ gating
    def daily_limit_active(self, now: Any) -> bool:
        return self.daily_limit_day is not None and _day(_ts(now)) == self.daily_limit_day

    def is_buy_allowed(self, sleeve: Sleeve, now: Any) -> bool:
        if self.killed or sleeve.halted:
            return False
        now = _ts(now)
        if sleeve.paused_until is not None and now < sleeve.paused_until:
            return False
        if self.daily_limit_active(now):
            return False
        return True

    def filter_deltas(
        self,
        sleeve: Sleeve,
        deltas: dict[str, float],
        now: Any,
        *,
        prices: dict[str, float] | None = None,
        sleeves: dict[str, Sleeve] | None = None,
        pending_buys: dict[str, float] | None = None,
    ) -> dict[str, float]:
        """Return ``deltas`` with disallowed buys removed (sells always pass).

        If ``prices`` and ``sleeves`` (all sleeves) are given and the symbol-exposure rule
        is enabled, buys are also scaled down so that, per coin, the quantity held by all
        sleeves plus ``pending_buys`` (already-queued buy quantities) plus this buy is
        worth at most ``max_symbol_exposure`` x total equity.
        """
        allowed = self.is_buy_allowed(sleeve, now)
        out = {s: d for s, d in deltas.items() if d < 0 or (d > 0 and allowed)}
        if not allowed or prices is None or sleeves is None or not self.exposure_check_enabled:
            return out
        total = sum(sl.equity(prices) for sl in sleeves.values())
        if total <= EPS:
            return out
        pending_buys = pending_buys or {}
        cap = float(self.cfg.max_symbol_exposure)
        for s, d in list(out.items()):
            if d <= 0:
                continue
            p = prices.get(s)
            if p is None or not (p > 0):
                continue
            held = sum(sl.qty(s) for sl in sleeves.values()) + max(0.0, pending_buys.get(s, 0.0))
            room = cap * total / p - held
            if room <= EPS:
                del out[s]
            elif d > room:
                out[s] = room
        return out

    def check_order(
        self, side: Side | str, amount: float, price: float, reference_price: float | None = None
    ) -> str | None:
        """Live-order sanity check. Returns a rejection reason, or None if OK."""
        notional = abs(amount) * price
        if self.cfg.max_order_jpy and notional > self.cfg.max_order_jpy + 1e-9:
            return f"order notional {notional:,.0f} JPY > max_order_jpy {self.cfg.max_order_jpy:,.0f}"
        if reference_price and reference_price > 0 and self.cfg.max_price_deviation:
            dev = abs(price / reference_price - 1.0)
            if dev > self.cfg.max_price_deviation:
                return (
                    f"{Side(side).value} price {price:,.6g} deviates {dev:.2%} from reference "
                    f"{reference_price:,.6g} (> {self.cfg.max_price_deviation:.2%})"
                )
        return None

    # ------------------------------------------------------------------ manual reset
    def reset_halt(
        self, sleeves: dict[str, Sleeve] | None = None, prices: dict[str, float] | None = None
    ) -> None:
        """Clear the kill switch and un-halt ``sleeves``. Peaks (portfolio + sleeves) are
        rebased to current equity immediately if ``prices`` is given, else on the next
        :meth:`on_mark`, so the kill switch does not re-fire on the old peak."""
        self.killed = False
        self.killed_at = None
        for sl in (sleeves or {}).values():
            sl.halted = False
            sl.paused_until = None
        if sleeves is not None and prices is not None:
            eqs = {sid: sl.equity(prices) for sid, sl in sleeves.items()}
            self._rebase(sleeves, eqs, sum(eqs.values()))
        else:
            self.rebase_pending = True

    def _rebase(self, sleeves: dict[str, Sleeve], eqs: dict[str, float], total: float) -> None:
        for sid, sl in sleeves.items():
            sl.peak_equity = eqs[sid]
        self.portfolio_peak = total
        self.rebase_pending = False

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict[str, Any]:
        return {
            "portfolio_peak": self.portfolio_peak,
            "day": _day_str(self.day),
            "day_start_equity": self.day_start_equity,
            "daily_limit_day": _day_str(self.daily_limit_day),
            "killed": self.killed,
            "killed_at": self.killed_at.isoformat() if self.killed_at is not None else None,
            "rebase_pending": self.rebase_pending,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any], cfg: RiskConfig | None = None) -> "RiskManager":
        rm = cls(cfg)
        pk = d.get("portfolio_peak")
        rm.portfolio_peak = float(pk) if pk is not None else None
        rm.day = _parse_day(d.get("day"))
        dse = d.get("day_start_equity")
        rm.day_start_equity = float(dse) if dse is not None else None
        rm.daily_limit_day = _parse_day(d.get("daily_limit_day"))
        rm.killed = bool(d.get("killed", False))
        rm.killed_at = pd.Timestamp(d["killed_at"]) if d.get("killed_at") else None
        rm.rebase_pending = bool(d.get("rebase_pending", False))
        return rm
