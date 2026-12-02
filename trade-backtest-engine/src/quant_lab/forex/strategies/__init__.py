"""FX strategies: London/NY overlap breakout, MTF trend pullback, Asian range reversion, hybrid,
plus Donchian trend following and hourly range reversion (not in ALL_STRATEGIES:
they need months of H1/H4 data)."""

from quant_lab.forex.strategies.asian_range_reversion import AsianRangeReversion
from quant_lab.forex.strategies.donchian_trend import DonchianTrend
from quant_lab.forex.strategies.hybrid import ForexHybrid
from quant_lab.forex.strategies.london_ny_breakout import LondonNYBreakout
from quant_lab.forex.strategies.mtf_trend_pullback import MTFTrendPullback
from quant_lab.forex.strategies.range_reversion import RangeReversion

ALL_STRATEGIES = (LondonNYBreakout, MTFTrendPullback, AsianRangeReversion, ForexHybrid)

__all__ = ["DonchianTrend", "RangeReversion", "LondonNYBreakout", "MTFTrendPullback", "AsianRangeReversion", "ForexHybrid", "ALL_STRATEGIES"]
