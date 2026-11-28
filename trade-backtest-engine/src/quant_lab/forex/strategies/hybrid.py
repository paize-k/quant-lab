"""Forex hybrid meta-strategy: a regime- and session-aware router."""

from __future__ import annotations

from datetime import datetime, time, timedelta
from typing import Dict, Sequence

from quant_lab.core.indicators import ADX, ATR, PercentileRank
from quant_lab.core.meta import MetaStrategy
from quant_lab.core.strategy import BaseStrategy, StrategyState
from quant_lab.core.types import Bar
from quant_lab.forex.config.sessions import is_rollover_window
from quant_lab.forex.strategies._tools import in_hours
from quant_lab.forex.strategies.asian_range_reversion import AsianRangeReversion
from quant_lab.forex.strategies.london_ny_breakout import LondonNYBreakout
from quant_lab.forex.strategies.mtf_trend_pullback import MTFTrendPullback

BLOCKED, ASIAN_QUIET, OVERLAP_TREND, SESSION_TREND, NONE = (
    "blocked", "asian_quiet", "overlap_trend", "session_trend", "none")


class ForexHybrid(MetaStrategy):
    """Route new entries by session and regime (ADX + ATR percentile):

    * **blocked**: the 21:00-23:00 UTC rollover window or within
      ``news_block_minutes`` of a listed high-impact news time. No entries.
    * **asian_quiet**: Asian hours and ATR percentile <= ``atr_pct_low``.
      Asian range reversion.
    * **overlap_trend**: London/NY overlap with ADX >= ``adx_trend``.
      London/NY breakout first, then the MTF pullback.
    * **session_trend**: other London/NY hours with ADX >= ``adx_trend``.
      MTF pullback.
    * otherwise no new entries.
    """

    name = "fx_hybrid"
    default_params = {
        "pair": "EUR_USD", "adx_period": 14, "adx_trend": 22.0, "atr_period": 14,
        "atr_pct_window": 200, "atr_pct_low": 0.5,
        "news_events": (), "news_block_minutes": 30,
        "breakout_params": {}, "pullback_params": {}, "asian_params": {},
    }

    def validate_params(self) -> None:
        p = self.params
        if not (0 <= p["atr_pct_low"] <= 1):
            raise ValueError("atr_pct_low must be in [0, 1]")
        for t in p["news_events"]:
            if not isinstance(t, datetime) or t.tzinfo is None:
                raise ValueError("news_events must be timezone-aware datetimes")

    def build_subs(self) -> Dict[str, BaseStrategy]:
        p = self.params
        self.adx, self.atr = ADX(p["adx_period"]), ATR(p["atr_period"])
        self.atr_rank = PercentileRank(p["atr_pct_window"])
        return {
            "breakout": LondonNYBreakout(**{"pair": p["pair"], **p["breakout_params"]}),
            "pullback": MTFTrendPullback(**p["pullback_params"]),
            "asian": AsianRangeReversion(**{"pair": p["pair"], **p["asian_params"]}),
        }

    def near_news(self, ts: datetime) -> bool:
        w = timedelta(minutes=self.params["news_block_minutes"])
        return any(abs(ts - t) <= w for t in self.params["news_events"])

    def classify(self, bar: Bar, adx, atr_pct) -> str:
        p = self.params
        if is_rollover_window(bar.ts) or self.near_news(bar.ts):
            return BLOCKED
        if in_hours(bar.ts, time(0), time(7)):
            return ASIAN_QUIET if atr_pct is not None and atr_pct <= p["atr_pct_low"] else NONE
        trending = adx is not None and adx >= p["adx_trend"]
        if trending and in_hours(bar.ts, time(13), time(17)):
            return OVERLAP_TREND
        if trending and in_hours(bar.ts, time(7), time(21)):
            return SESSION_TREND
        return NONE

    def candidates(self, bar: Bar, state: StrategyState) -> Sequence[str]:
        adx = self.adx.update(bar.high, bar.low, bar.close)
        atr = self.atr.update(bar.high, bar.low, bar.close)
        atr_pct = self.atr_rank.update(atr) if atr is not None else None
        self.regime = self.classify(bar, adx, atr_pct)
        return {ASIAN_QUIET: ("asian",), OVERLAP_TREND: ("breakout", "pullback"),
                SESSION_TREND: ("pullback",)}.get(self.regime, ())
