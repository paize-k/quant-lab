"""Circuit breakers: hard rules that stop new risk when something is wrong.

* **Daily loss**: equity <= day-start equity x (1 - max_daily_loss)
  (default 2%). Locks new entries until the next trading day.
* **Loss streak**: ``max_consecutive_losses`` losing trades in a row
  (default 4). Locks until the next trading day. A streak is a cheap signal
  that the market regime no longer suits the strategy (or something is broken).
* **Stale feed**: no market data for more than ``stale_feed_seconds``
  (default 2s). Blocks entries while it lasts: deciding on old prices is
  deciding blind. It clears itself when data resumes.

Open positions keep their server-side stop through all of these. A lockout
stops the bot *adding* risk; it does not panic-close.

The same rules run in the backtester (``BacktestConfig.max_daily_loss`` and
``max_consecutive_losses``), so a backtest shows how often they would fire.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Optional
from zoneinfo import ZoneInfo

from quant_lab.core.live.store import StateStore


@dataclass(frozen=True)
class BreakerConfig:
    max_daily_loss: float = 0.02
    max_consecutive_losses: int = 4
    stale_feed_seconds: float = 2.0
    day_tz: str = "UTC"


class CircuitBreakers:
    def __init__(self, cfg: BreakerConfig, store: StateStore,
                 report: Optional[Callable[..., None]] = None) -> None:
        self.cfg, self.store = cfg, store
        self.stale = False
        # report(event, level, **fields): JSON log + SQLite + webhook. Falls
        # back to SQLite only, so breaker events are never lost.
        self._log = report or (lambda event, level="info", **f: store.log_event(event, level, **f))

    # persisted fields -------------------------------------------------
    @property
    def lock_reason(self) -> Optional[str]:
        return self.store.get("lock_reason")

    @property
    def streak(self) -> int:
        return int(self.store.get("loss_streak", 0))

    @property
    def day_start_equity(self) -> Optional[float]:
        return self.store.get("day_start_equity")

    def _trip(self, reason: str, **data) -> bool:
        if self.lock_reason is None:
            self.store.set(lock_reason=reason)
            self._log("breaker_trip", "warning", reason=reason, **data)
            return True
        return False

    # updates ------------------------------------------------------------
    def on_bar(self, ts: datetime, equity: float) -> bool:
        """Roll the trading day if needed, then check daily loss. Returns True
        when a breaker trips on this call."""
        day = ts.astimezone(ZoneInfo(self.cfg.day_tz)).date().isoformat()
        if self.store.get("trading_day") != day:
            self.store.set(trading_day=day, day_start_equity=equity, loss_streak=0, lock_reason=None)
            self._log("new_trading_day", "info", day=day, equity=equity)
        start = self.day_start_equity
        if start and equity <= start * (1 - self.cfg.max_daily_loss):
            return self._trip("daily_loss", equity=equity, day_start_equity=start)
        return False

    def on_trade_closed(self, net_pnl: float) -> bool:
        streak = self.streak + 1 if net_pnl < 0 else 0
        self.store.set(loss_streak=streak)
        if streak >= self.cfg.max_consecutive_losses:
            return self._trip("loss_streak", streak=streak)
        return False

    def check_feed(self, now: datetime, last_update: Optional[datetime]) -> bool:
        """True while the feed is stale. Logs once on going stale and once
        on recovery."""
        stale = last_update is None or (now - last_update).total_seconds() > self.cfg.stale_feed_seconds
        if stale != self.stale:
            self.stale = stale
            self._log("feed_stale" if stale else "feed_recovered",
                                 "warning" if stale else "info",
                                 last_update=last_update, now=now)
        return stale

    def entry_block(self) -> Optional[str]:
        if self.stale:
            return "stale_feed"
        return self.lock_reason
