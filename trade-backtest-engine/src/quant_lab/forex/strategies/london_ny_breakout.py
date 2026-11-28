"""London / New York overlap momentum breakout after a quiet Asian session."""

from __future__ import annotations

from collections import deque
from datetime import time

from quant_lab.core.strategy import BaseStrategy, StrategyState
from quant_lab.core.types import Bar, Signal, SignalAction
from quant_lab.forex.config.pairs import get_pair
from quant_lab.forex.strategies._tools import bar_date, in_hours


class LondonNYBreakout(BaseStrategy):
    """Record the Asian range (00:00-07:00 UTC). If it was narrow compared
    with recent Asian ranges (``compression_ratio``), trade the first close
    beyond it +/- ``buffer_pips`` during the London/NY overlap (13:00-17:00
    UTC). Stop at the middle of the Asian range, target ``target_r`` R,
    and exit anything still open at ``exit_time`` (before the rollover)."""

    name = "fx_london_ny_breakout"
    default_params = {
        "pair": "EUR_USD", "compression_ratio": 0.8, "lookback_days": 10, "buffer_pips": 2.0,
        "target_r": 2.0, "entry_start": time(13, 0), "entry_end": time(17, 0),
        "exit_time": time(20, 0), "min_stop_pips": 5.0,
    }

    def validate_params(self) -> None:
        p = self.params
        if p["compression_ratio"] <= 0 or p["target_r"] <= 0 or p["lookback_days"] < 1:
            raise ValueError("compression_ratio, target_r and lookback_days must be positive")

    @property
    def max_history(self):
        return 2

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self.reset()

    def reset(self) -> None:
        self.pip = get_pair(self.params["pair"], profile=None).pip_size
        self.day = None
        self.asia_high = self.asia_low = None
        self.past_ranges: deque = deque(maxlen=self.params["lookback_days"])
        self.compressed = False
        self.traded = False
        self.range_closed = False

    def _new_day(self, d) -> None:
        self.day = d
        self.asia_high = self.asia_low = None
        self.compressed = self.traded = self.range_closed = False

    def on_bar(self, bar: Bar, state: StrategyState) -> Signal:
        p = self.params
        d = bar_date(bar.ts)
        if d != self.day:
            self._new_day(d)
        if in_hours(bar.ts, time(0), time(7)):
            self.asia_high = bar.high if self.asia_high is None else max(self.asia_high, bar.high)
            self.asia_low = bar.low if self.asia_low is None else min(self.asia_low, bar.low)
            return Signal.hold()
        if not self.range_closed and self.asia_high is not None:
            rng = self.asia_high - self.asia_low
            avg = sum(self.past_ranges) / len(self.past_ranges) if self.past_ranges else None
            self.compressed = avg is not None and rng <= p["compression_ratio"] * avg
            self.past_ranges.append(rng)
            self.range_closed = True

        if not state.position.is_flat:
            if in_hours(bar.ts, p["exit_time"], time(23, 59, 59)):
                return Signal(SignalAction.EXIT, tag=self.name)
            return Signal.hold()
        if (self.traded or not self.compressed or self.asia_high is None
                or not in_hours(bar.ts, p["entry_start"], p["entry_end"])):
            return Signal.hold()

        buf = p["buffer_pips"] * self.pip
        mid = (self.asia_high + self.asia_low) / 2
        min_stop = p["min_stop_pips"] * self.pip
        if bar.close > self.asia_high + buf:
            stop = min(mid, bar.close - min_stop)
            self.traded = True
            return Signal(SignalAction.ENTER_LONG, stop_loss=stop,
                          take_profit=bar.close + p["target_r"] * (bar.close - stop), tag=self.name)
        if bar.close < self.asia_low - buf:
            stop = max(mid, bar.close + min_stop)
            self.traded = True
            return Signal(SignalAction.ENTER_SHORT, stop_loss=stop,
                          take_profit=bar.close - p["target_r"] * (stop - bar.close), tag=self.name)
        return Signal.hold()
