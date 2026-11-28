"""Asian (Tokyo) range mean reversion: fade false breakouts."""

from __future__ import annotations

from datetime import time

from quant_lab.core.strategy import BaseStrategy, StrategyState
from quant_lab.core.types import Bar, Signal, SignalAction
from quant_lab.forex.config.pairs import get_pair
from quant_lab.forex.strategies._tools import bar_date, in_hours


class AsianRangeReversion(BaseStrategy):
    """Build a range over the first ``range_hours`` of the Asian session
    (from 00:00 UTC). Until ``entry_end``, when a bar pokes outside the range
    but closes back inside it (a false breakout), fade it: stop
    ``buffer_pips`` beyond the poke, target the range midpoint. Skip wide
    ranges (``max_range_pips``): reversion works in quiet markets. Exit
    anything left at ``exit_time`` (the London open).

    Cost gate: the target distance must be at least ``min_reward_spread``
    times the bar's bid/ask spread. Asian ranges are small, so the spread
    can eat most of the reward; this skips trades where it would. Bars
    without quotes skip the gate. Set it to 0 to switch it off."""

    name = "fx_asian_range_reversion"
    default_params = {
        "pair": "EUR_USD", "range_hours": 3, "entry_end": time(6, 0), "exit_time": time(7, 0),
        "max_range_pips": 30.0, "buffer_pips": 2.0, "min_stop_pips": 4.0, "max_trades": 2,
        "min_reward_spread": 3.0,
    }

    def validate_params(self) -> None:
        p = self.params
        if not (1 <= p["range_hours"] < 7):
            raise ValueError("range_hours must be 1..6")
        if p["max_range_pips"] <= 0:
            raise ValueError("max_range_pips must be positive")
        if p["min_reward_spread"] < 0:
            raise ValueError("min_reward_spread must be >= 0")

    @property
    def max_history(self):
        return 2

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self.reset()

    def reset(self) -> None:
        self.pip = get_pair(self.params["pair"], profile=None).pip_size
        self.day = None
        self.high = self.low = None
        self.trades = 0

    def on_bar(self, bar: Bar, state: StrategyState) -> Signal:
        p = self.params
        d = bar_date(bar.ts)
        if d != self.day:
            self.day, self.high, self.low, self.trades = d, None, None, 0

        if not state.position.is_flat:
            if in_hours(bar.ts, p["exit_time"], time(23, 59, 59)):
                return Signal(SignalAction.EXIT, tag=self.name)
            return Signal.hold()

        if in_hours(bar.ts, time(0), time(p["range_hours"])):
            self.high = bar.high if self.high is None else max(self.high, bar.high)
            self.low = bar.low if self.low is None else min(self.low, bar.low)
            return Signal.hold()
        if (self.high is None or self.trades >= p["max_trades"]
                or not in_hours(bar.ts, time(p["range_hours"]), p["entry_end"])):
            return Signal.hold()
        if (self.high - self.low) / self.pip > p["max_range_pips"]:
            return Signal.hold()

        mid = (self.high + self.low) / 2
        if bar.has_quotes and p["min_reward_spread"] > 0:
            spread = bar.ask_close - bar.bid_close
            if abs(bar.close - mid) < p["min_reward_spread"] * spread:
                return Signal.hold()
        buf, min_stop = p["buffer_pips"] * self.pip, p["min_stop_pips"] * self.pip
        if bar.high > self.high and self.low < bar.close < self.high:
            self.trades += 1
            stop = max(bar.high + buf, bar.close + min_stop)
            return Signal(SignalAction.ENTER_SHORT, stop_loss=stop, take_profit=mid, tag=self.name)
        if bar.low < self.low and self.low < bar.close < self.high:
            self.trades += 1
            stop = min(bar.low - buf, bar.close - min_stop)
            return Signal(SignalAction.ENTER_LONG, stop_loss=stop, take_profit=mid, tag=self.name)
        return Signal.hold()
