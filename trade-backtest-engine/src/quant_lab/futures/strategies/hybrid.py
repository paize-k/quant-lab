"""Futures hybrid meta-strategy: a regime router over the three strategies."""

from __future__ import annotations

from datetime import time
from typing import Dict, Optional, Sequence
from zoneinfo import ZoneInfo

from quant_lab.core.indicators import ADX, ATR, PercentileRank
from quant_lab.core.meta import MetaStrategy
from quant_lab.core.strategy import BaseStrategy, StrategyState
from quant_lab.core.types import Bar
from quant_lab.futures.config.sessions import CHICAGO
from quant_lab.futures.strategies._session import SessionClock
from quant_lab.futures.strategies.opening_range_breakout import OpeningRangeBreakout
from quant_lab.futures.strategies.trend_momentum import TrendMomentum
from quant_lab.futures.strategies.vwap_reversion import VWAPReversion

TREND, RANGE, NEUTRAL, CLOSED = "trend", "range", "neutral", "closed"
_CT = ZoneInfo(CHICAGO)


class FuturesHybrid(MetaStrategy):
    """Classify each bar's regime with ADX and the ATR percentile:

    * **trend**: ADX >= ``adx_trend`` and ATR percentile >= ``atr_pct_high``.
      New entries come from ORB first, then Trend Momentum.
    * **range**: ADX <= ``adx_range``. New entries come from VWAP reversion.
    * **neutral**: in between. No new entries.
    * **closed**: the lunch window (``lunch_start``-``lunch_end`` CT) or
      outside RTH. No new entries.

    Position ownership and warm-up are handled by ``core.meta.MetaStrategy``.
    """

    name = "futures_hybrid"
    default_params = {
        "sessions_key": "cme_equity", "adx_period": 14, "adx_trend": 25.0, "adx_range": 20.0,
        "atr_period": 14, "atr_pct_window": 100, "atr_pct_high": 0.5,
        "lunch_start": time(11, 30), "lunch_end": time(13, 0),
        "trend_params": {}, "vwap_params": {}, "orb_params": {},
    }

    def validate_params(self) -> None:
        p = self.params
        if p["adx_range"] > p["adx_trend"]:
            raise ValueError("adx_range must be <= adx_trend")
        if not (0 <= p["atr_pct_high"] <= 1):
            raise ValueError("atr_pct_high must be in [0, 1]")

    def build_subs(self) -> Dict[str, BaseStrategy]:
        p = self.params
        key = p["sessions_key"]
        self.clock = SessionClock(key)
        self.adx, self.atr = ADX(p["adx_period"]), ATR(p["atr_period"])
        self.atr_rank = PercentileRank(p["atr_pct_window"])
        return {
            "orb": OpeningRangeBreakout(**{"sessions_key": key, **p["orb_params"]}),
            "trend": TrendMomentum(**p["trend_params"]),
            "vwap": VWAPReversion(**{"sessions_key": key, **p["vwap_params"]}),
        }

    def classify(self, bar: Bar, adx: Optional[float], atr_pct: Optional[float]) -> str:
        p = self.params
        if self.clock.sessions is not None and self.clock.rth_open(bar.ts) is None:
            return CLOSED
        if p["lunch_start"] <= bar.ts.astimezone(_CT).time() < p["lunch_end"]:
            return CLOSED
        if adx is None:
            return NEUTRAL
        if adx >= p["adx_trend"] and atr_pct is not None and atr_pct >= p["atr_pct_high"]:
            return TREND
        if adx <= p["adx_range"]:
            return RANGE
        return NEUTRAL

    def candidates(self, bar: Bar, state: StrategyState) -> Sequence[str]:
        adx = self.adx.update(bar.high, bar.low, bar.close)
        atr = self.atr.update(bar.high, bar.low, bar.close)
        atr_pct = self.atr_rank.update(atr) if atr is not None else None
        self.regime = self.classify(bar, adx, atr_pct)
        return {TREND: ("orb", "trend"), RANGE: ("vwap",)}.get(self.regime, ())
