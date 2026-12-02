"""Hourly mean reversion in quiet, range-bound markets."""

from __future__ import annotations

from quant_lab.core.indicators import ADX, ATR, SMA, RollingStd
from quant_lab.core.strategy import BaseStrategy, StrategyState
from quant_lab.core.types import Bar, Side, Signal, SignalAction


class RangeReversion(BaseStrategy):
    """Fade stretched moves when the market is not trending.

    * **Stretch:** z = (close - SMA(``period``)) / std(``period``).
    * **Filter:** ADX(``adx_period``) below ``adx_max`` (no strong trend).
      Fading a trend is how mean reversion blows up.
    * **Entry:** sell when z >= ``z_entry``, buy when z <= -``z_entry``.
    * **Exit:** target the moving average (moved with it every bar), stop
      ``atr_stop`` ATRs away, and give up after ``max_bars`` bars.

    Designed for 1-hour candles. The engine already blocks new entries in
    the 21:00-23:00 UTC rollover window, when spreads are wide.
    """

    name = "fx_range_reversion"
    default_params = {
        "period": 20, "z_entry": 2.0, "adx_period": 14, "adx_max": 20.0,
        "atr_period": 14, "atr_stop": 2.0, "max_bars": 24,
    }

    def validate_params(self) -> None:
        p = self.params
        if p["period"] < 3 or p["z_entry"] <= 0 or p["atr_stop"] <= 0 or p["max_bars"] < 1:
            raise ValueError("period >= 3, z_entry > 0, atr_stop > 0, max_bars >= 1 required")

    @property
    def max_history(self):
        return 2

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self.reset()

    def reset(self) -> None:
        p = self.params
        self.sma, self.sd = SMA(p["period"]), RollingStd(p["period"])
        self.adx, self.atr = ADX(p["adx_period"]), ATR(p["atr_period"])
        self.held = 0

    def on_bar(self, bar: Bar, state: StrategyState) -> Signal:
        p = self.params
        mid, sd = self.sma.update(bar.close), self.sd.update(bar.close)
        adx, atr = self.adx.update(bar.high, bar.low, bar.close), self.atr.update(bar.high, bar.low, bar.close)
        pos = state.position
        if not pos.is_flat:
            self.held += 1
            if self.held >= p["max_bars"]:
                return Signal(SignalAction.EXIT, tag=self.name)
            if mid is not None:
                # follow the mean; exit at market if it has already been crossed
                if (pos.side is Side.LONG and bar.close >= mid) or (pos.side is Side.SHORT and bar.close <= mid):
                    return Signal(SignalAction.EXIT, tag=self.name)
                return Signal(SignalAction.MODIFY, take_profit=mid, tag=self.name)
            return Signal.hold()
        self.held = 0
        if None in (mid, sd, adx, atr) or sd <= 0 or adx >= p["adx_max"]:
            return Signal.hold()
        z = (bar.close - mid) / sd
        dist = p["atr_stop"] * atr
        if z >= p["z_entry"]:
            return Signal(SignalAction.ENTER_SHORT, stop_loss=bar.close + dist, take_profit=mid, tag=self.name)
        if z <= -p["z_entry"]:
            return Signal(SignalAction.ENTER_LONG, stop_loss=bar.close - dist, take_profit=mid, tag=self.name)
        return Signal.hold()
