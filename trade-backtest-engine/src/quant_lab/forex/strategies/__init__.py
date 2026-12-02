"""FX strategies: London/NY overlap breakout, MTF trend pullback, Asian range reversion, hybrid,
and slow Donchian trend following (not in ALL_STRATEGIES: it needs months of H1/H4 data)."""

from quant_lab.forex.strategies.asian_range_reversion import AsianRangeReversion
from quant_lab.forex.strategies.donchian_trend import DonchianTrend
from quant_lab.forex.strategies.hybrid import ForexHybrid
from quant_lab.forex.strategies.london_ny_breakout import LondonNYBreakout
from quant_lab.forex.strategies.mtf_trend_pullback import MTFTrendPullback

ALL_STRATEGIES = (LondonNYBreakout, MTFTrendPullback, AsianRangeReversion, ForexHybrid)

__all__ = ["DonchianTrend", "LondonNYBreakout", "MTFTrendPullback", "AsianRangeReversion", "ForexHybrid", "ALL_STRATEGIES"]
