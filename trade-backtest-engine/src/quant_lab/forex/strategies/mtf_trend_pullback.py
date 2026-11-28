"""Multi-timeframe trend pullback: higher-timeframe trend, lower-timeframe entry."""

from __future__ import annotations

from datetime import time
from typing import Optional

from quant_lab.core.indicators import ADX, ATR, EMA, RSI, SMA, RollingStd
from quant_lab.core.strategy import BaseStrategy, StrategyState
from quant_lab.core.types import Bar, Side, Signal, SignalAction
from quant_lab.forex.strategies._tools import HTFAggregator, RollingHurst, in_hours


class MTFTrendPullback(BaseStrategy):
    """Trend filter on completed higher-timeframe bars (default 4H):
    close vs EMA(``htf_ema``), ADX >= ``adx_min`` and, optionally, a Hurst
    exponent >= ``hurst_min`` (the series is persistent rather than random).

    Entries on the trading timeframe: in an HTF uptrend, buy a pullback when
    the close is at/below the lower Bollinger band *or* RSI <= ``rsi_long``;
    mirror for shorts. Stop ``atr_stop`` ATRs away, target ``target_r`` R.
    Exits early if the HTF trend flips. Trades London and New York hours only.
    """

    name = "fx_mtf_trend_pullback"
    default_params = {
        "htf_minutes": 240, "htf_ema": 50, "htf_adx": 14, "adx_min": 20.0,
        "use_hurst": True, "hurst_window": 64, "hurst_min": 0.5,
        "bb_period": 20, "bb_k": 2.0, "rsi_period": 14, "rsi_long": 40.0, "rsi_short": 60.0,
        "atr_period": 14, "atr_stop": 1.5, "target_r": 2.0,
        "trade_start": time(7, 0), "trade_end": time(20, 0),
    }

    def validate_params(self) -> None:
        p = self.params
        if not (0 < p["rsi_long"] < p["rsi_short"] < 100):
            raise ValueError("need 0 < rsi_long < rsi_short < 100")
        if p["atr_stop"] <= 0 or p["target_r"] <= 0:
            raise ValueError("atr_stop and target_r must be positive")

    @property
    def max_history(self):
        return 2

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self.reset()

    def reset(self) -> None:
        p = self.params
        self.htf = HTFAggregator(p["htf_minutes"])
        self.htf_ema, self.htf_adx = EMA(p["htf_ema"]), ADX(p["htf_adx"])
        self.hurst = RollingHurst(p["hurst_window"])
        self.htf_close: Optional[float] = None
        self.bb_mid, self.bb_sd = SMA(p["bb_period"]), RollingStd(p["bb_period"])
        self.rsi, self.atr = RSI(p["rsi_period"]), ATR(p["atr_period"])

    def htf_trend(self) -> Side:
        p = self.params
        ema, adx = self.htf_ema.value, self.htf_adx.value
        if self.htf_close is None or ema is None or adx is None or not self.htf_ema.ready:
            return Side.FLAT
        if adx < p["adx_min"]:
            return Side.FLAT
        if p["use_hurst"] and (self.hurst.value is None or self.hurst.value < p["hurst_min"]):
            return Side.FLAT
        if self.htf_close > ema:
            return Side.LONG
        if self.htf_close < ema:
            return Side.SHORT
        return Side.FLAT

    def on_bar(self, bar: Bar, state: StrategyState) -> Signal:
        p = self.params
        done = self.htf.update(bar.ts, bar.open, bar.high, bar.low, bar.close)
        if done is not None:
            self.htf_close = done.close
            self.htf_ema.update(done.close)
            self.htf_adx.update(done.high, done.low, done.close)
            self.hurst.update(done.close)
        mid, sd = self.bb_mid.update(bar.close), self.bb_sd.update(bar.close)
        rsi, atr = self.rsi.update(bar.close), self.atr.update(bar.high, bar.low, bar.close)
        trend = self.htf_trend()

        pos = state.position
        if not pos.is_flat:
            if trend is not pos.side:
                return Signal(SignalAction.EXIT, tag=self.name)
            return Signal.hold()
        if None in (mid, sd, rsi, atr) or trend is Side.FLAT:
            return Signal.hold()
        if not in_hours(bar.ts, p["trade_start"], p["trade_end"]):
            return Signal.hold()

        lower, upper = mid - p["bb_k"] * sd, mid + p["bb_k"] * sd
        dist = p["atr_stop"] * atr
        if trend is Side.LONG and (bar.close <= lower or rsi <= p["rsi_long"]):
            return Signal(SignalAction.ENTER_LONG, stop_loss=bar.close - dist,
                          take_profit=bar.close + p["target_r"] * dist, tag=self.name)
        if trend is Side.SHORT and (bar.close >= upper or rsi >= p["rsi_short"]):
            return Signal(SignalAction.ENTER_SHORT, stop_loss=bar.close + dist,
                          take_profit=bar.close - p["target_r"] * dist, tag=self.name)
        return Signal.hold()
