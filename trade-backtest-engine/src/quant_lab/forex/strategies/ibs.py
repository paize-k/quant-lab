"""IBS mean reversion on US index CFDs, for the paper forward test of the
anomaly-lab result (anomaly_lab.py family 2b, 21 Dec 2026).

Internal bar strength of today's cash session (09:30-16:00 New York):

    IBS = (price - session low) / (session high - session low)

measured on the 5-minute bar that closes at ``decide`` (15:55). The engine
fills a market order at the next bar's open, so the trade happens in the
last five minutes of the session.

* Flat: buy when IBS < ``entry`` and (with ``ma`` > 0) the 15:55 price is
  above the average of the last ``ma`` session closes.
* Long: sell at the first 15:55 decision where IBS > ``exit``, or once the
  trade has been held ``max_days`` nights.
* Protective stop ``stop_atr`` x the daily-range ATR below the entry. The
  backtest had no stop; this one is wide (it should almost never trigger)
  and exists so the engine can size the position and a broken feed can't
  leave an unlimited loss.

Daily history for the moving average and ATR: ``seed_daily`` takes past
daily candles (the runner passes OANDA daily candles at start-up); every
session the bot sees afterwards replaces the seeded value for that date.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta
from typing import Dict, Iterable, Optional, Tuple

from quant_lab.core.indicators import Wilder
from quant_lab.core.strategy import BaseStrategy, StrategyState
from quant_lab.core.types import Bar, Side, Signal, SignalAction

_EPS = timedelta(seconds=1)


def _t(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


class IBSMeanReversion(BaseStrategy):
    name = "idx_ibs"
    default_params = {"tz": "America/New_York", "open_time": "09:30", "close_time": "16:00", "decide": "15:55",
                      "entry": 0.1, "exit": 0.7, "max_days": 3, "ma": 200, "stop_atr": 3.0, "atr_period": 14}

    def validate_params(self) -> None:
        p = self.params
        if not 0 < p["entry"] < p["exit"] < 1:
            raise ValueError("need 0 < entry < exit < 1")
        if p["max_days"] < 1 or p["ma"] < 0 or p["stop_atr"] <= 0:
            raise ValueError("max_days >= 1, ma >= 0, stop_atr > 0")
        if not _t(p["open_time"]) < _t(p["decide"]) < _t(p["close_time"]):
            raise ValueError("need open_time < decide < close_time")

    @property
    def max_history(self):
        return 1

    def __init__(self, **params) -> None:
        super().__init__(**params)
        from zoneinfo import ZoneInfo
        self.zone = ZoneInfo(self.params["tz"])
        self.reset()

    def reset(self) -> None:
        """Clears the session state but keeps the daily history: the live bot
        calls reset() at start-up, after the runner has seeded it."""
        if not hasattr(self, "closes"):
            self.closes: Dict[date, float] = {}
            self.ranges: Dict[date, float] = {}
        self.day: Optional[date] = None
        self.hi = self.lo = self.last = None
        self.held = 0
        self.last_ibs: Optional[float] = None

    # ------------------------------------------------------------ history
    def seed_daily(self, candles: Iterable[Tuple[date, float, float, float]]) -> None:
        """(trading date, high, low, close) of past days, oldest first."""
        for d, h, l, c in candles:
            self.closes.setdefault(d, c)
            self.ranges.setdefault(d, h - l)

    def _finish_day(self) -> None:
        if self.day is not None and self.last is not None:
            self.closes[self.day] = self.last
            self.ranges[self.day] = self.hi - self.lo

    def ma_value(self, before: date) -> Optional[float]:
        n = self.params["ma"]
        past = [c for d, c in sorted(self.closes.items()) if d < before][-n:]
        return sum(past) / n if n and len(past) == n else None

    def atr_value(self, before: date) -> Optional[float]:
        k = self.params["atr_period"]
        past = [r for d, r in sorted(self.ranges.items()) if d < before]
        if len(past) < k:
            return None
        w = Wilder(k)
        v = None
        for r in past[-5 * k:]:
            v = w.update(r)
        return v

    # --------------------------------------------------------------- core
    def on_bar(self, bar: Bar, state: StrategyState) -> Signal:
        p = self.params
        loc = (bar.ts - _EPS).astimezone(self.zone)               # a time inside the bar
        if loc.date() != self.day:
            self._finish_day()
            self.day = loc.date()
            self.hi = self.lo = self.last = None
        if not _t(p["open_time"]) <= loc.time() < _t(p["close_time"]):
            return Signal.hold()
        self.hi = bar.high if self.hi is None else max(self.hi, bar.high)
        self.lo = bar.low if self.lo is None else min(self.lo, bar.low)
        self.last = bar.close
        if bar.ts.astimezone(self.zone).time() != _t(p["decide"]):
            return Signal.hold()

        rng = self.hi - self.lo
        ibs = (bar.close - self.lo) / rng if rng > 0 else None
        self.last_ibs = ibs
        if state.position.side is Side.LONG:
            self.held += 1
            if (ibs is not None and ibs > p["exit"]) or self.held > p["max_days"]:
                self.held = 0
                return Signal(SignalAction.EXIT, tag=self.name, meta={"ibs": ibs})
            return Signal.hold()
        self.held = 0                                             # flat (or stopped out)
        if ibs is None or ibs >= p["entry"]:
            return Signal.hold()
        if p["ma"]:
            ma = self.ma_value(self.day)
            if ma is None or bar.close <= ma:
                return Signal.hold()
        atr = self.atr_value(self.day)
        if atr is None or atr <= 0:
            return Signal.hold()
        self.held = 1
        return Signal(SignalAction.ENTER_LONG, stop_loss=bar.close - p["stop_atr"] * atr, tag=self.name,
                      meta={"ibs": round(ibs, 3)})
