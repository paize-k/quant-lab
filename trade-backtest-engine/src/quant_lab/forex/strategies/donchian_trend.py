"""Slow trend following: Donchian channel breakout on daily or 4H signals,
ATR stop, trailing exit channel."""

from __future__ import annotations

from typing import Optional

from quant_lab.core.indicators import ATR, EMA, Donchian
from quant_lab.core.strategy import BaseStrategy, StrategyState
from quant_lab.core.types import Bar, Side, Signal, SignalAction
from quant_lab.forex.strategies._tools import HTFAggregator


class DonchianTrend(BaseStrategy):
    """Classic "turtle"-style trend following, the best-documented FX edge.

    Signals are computed on completed ``signal_minutes`` bars (1440 = daily,
    240 = 4H) built from whatever candles are fed in, so the same strategy
    runs on H1 or H4 data. Feed candles aligned to UTC (the downloader does
    this for H1/H4/D) so daily bars close at 00:00 UTC, outside rollover.

    * **Entry:** the signal bar closes above the highest high of the previous
      ``entry_channel`` signal bars (long) or below the lowest low (short),
      in the direction of the trend filter: close vs EMA(``trend_ema``).
      ``trend_ema=0`` switches the filter off.
    * **Initial stop:** ``atr_stop`` x ATR(``atr_period``) from the close.
      Position size comes from this distance, so a wide stop means a small
      position: the risk per trade stays the same.
    * **Exit:** the stop trails to the lowest low (long) / highest high
      (short) of the last ``exit_channel`` signal bars, and never loosens.
      No profit target: trend following makes its money on a few long
      trends, so capping winners destroys the edge.
    """

    name = "fx_donchian_trend"
    default_params = {
        "signal_minutes": 1440, "entry_channel": 20, "exit_channel": 10,
        "trend_ema": 100, "atr_period": 20, "atr_stop": 2.0,
    }

    def validate_params(self) -> None:
        p = self.params
        if p["signal_minutes"] <= 0 or (24 * 60) % p["signal_minutes"]:
            raise ValueError("signal_minutes must divide a day, e.g. 240 or 1440")
        if not (2 <= p["exit_channel"] <= p["entry_channel"]):
            raise ValueError("need 2 <= exit_channel <= entry_channel")
        if p["atr_stop"] <= 0 or p["atr_period"] < 2 or p["trend_ema"] < 0:
            raise ValueError("atr_stop > 0, atr_period >= 2 and trend_ema >= 0 required")

    @property
    def max_history(self):
        return 2

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self.reset()

    def reset(self) -> None:
        p = self.params
        self.htf = HTFAggregator(p["signal_minutes"])
        self.entry_ch = Donchian(p["entry_channel"])
        self.exit_ch = Donchian(p["exit_channel"])
        self.ema = EMA(p["trend_ema"]) if p["trend_ema"] else None
        self.atr = ATR(p["atr_period"])

    def on_bar(self, bar: Bar, state: StrategyState) -> Signal:
        done = self.htf.update(bar.ts, bar.open, bar.high, bar.low, bar.close)
        if done is None:
            return Signal.hold()
        # Donchian levels exclude the bar just closed, so close > e_hi is a real breakout
        e_hi, e_lo = self.entry_ch.update(done.high, done.low)
        x_hi, x_lo = self.exit_ch.update(done.high, done.low)
        ema = self.ema.update(done.close) if self.ema else None
        atr = self.atr.update(done.high, done.low, done.close)

        pos = state.position
        if pos.side is Side.LONG:
            return self._trail(pos.stop_loss, x_lo, long=True)
        if pos.side is Side.SHORT:
            return self._trail(pos.stop_loss, x_hi, long=False)

        if None in (e_hi, e_lo, atr) or (self.ema and (ema is None or not self.ema.ready)):
            return Signal.hold()
        dist = self.params["atr_stop"] * atr
        c = done.close
        if c > e_hi and (ema is None or c > ema):
            return Signal(SignalAction.ENTER_LONG, stop_loss=c - dist, tag=self.name)
        if c < e_lo and (ema is None or c < ema):
            return Signal(SignalAction.ENTER_SHORT, stop_loss=c + dist, tag=self.name)
        return Signal.hold()

    def _trail(self, stop: Optional[float], level: Optional[float], long: bool) -> Signal:
        if level is None:
            return Signal.hold()
        if stop is None or (long and level > stop) or (not long and level < stop):
            return Signal(SignalAction.MODIFY, stop_loss=level, tag=self.name)
        return Signal.hold()
