import math
from datetime import datetime, time, timedelta, timezone

import numpy as np
import pytest

from quant_lab.core.data import bars_from_dataframe
from quant_lab.forex.config import ROLLOVER, get_pair
from quant_lab.forex.data import add_modeled_spread
from quant_lab.forex.data.synthetic import synthetic_fx
from quant_lab.forex.engine import run_backtest
from quant_lab.forex.strategies import (
    ALL_STRATEGIES, AsianRangeReversion, ForexHybrid, LondonNYBreakout, MTFTrendPullback,
)
from quant_lab.forex.strategies._tools import HTFAggregator, hurst_exponent, in_hours

UTC = timezone.utc
EUR = get_pair("EUR_USD")


@pytest.fixture(scope="module")
def bars():
    df = add_modeled_spread(synthetic_fx(EUR, days=120, seed=7), EUR)
    return list(bars_from_dataframe(df, symbol="EUR_USD"))


@pytest.mark.parametrize("cls", ALL_STRATEGIES)
def test_each_strategy_trades_and_never_enters_at_rollover(cls, bars):
    res = run_backtest(cls(), bars, EUR)
    assert res.trades, cls.__name__
    for t in res.trades:
        # entry fills on the bar after the signal; the signal bar closed 15 min earlier
        assert not ROLLOVER.contains(t.entry_ts - timedelta(minutes=15))


def test_session_windows_respected(bars):
    for t in run_backtest(AsianRangeReversion(), bars, EUR).trades:
        assert in_hours(t.entry_ts - timedelta(minutes=15), time(0), time(7))
    for t in run_backtest(LondonNYBreakout(), bars, EUR).trades:
        assert in_hours(t.entry_ts - timedelta(minutes=15), time(13), time(17))
        # exit decided on the bar closing 20:15, filled at the next bar's open
        # (that bar is stamped with its close, 20:30)
        if t.exit_reason == "signal":
            assert t.exit_ts.astimezone(UTC).time() <= time(20, 30)


def test_hybrid_tags_and_news_block(bars):
    res = run_backtest(ForexHybrid(), bars, EUR)
    assert res.trades and all(t.tag.startswith("fx_hybrid:") for t in res.trades)
    # Block a whole day of news and check nothing is entered then
    day = res.trades[0].entry_ts.astimezone(UTC).replace(hour=12, minute=0)
    blocked = ForexHybrid(news_events=(day,), news_block_minutes=12 * 60)
    for t in run_backtest(blocked, bars, EUR).trades:
        assert abs((t.entry_ts - timedelta(minutes=15)) - day) > timedelta(hours=12)


def test_htf_aggregator_only_emits_completed_bars():
    agg = HTFAggregator(60)
    t0 = datetime(2026, 3, 2, 0, 0, tzinfo=UTC)
    out = [agg.update(t0 + timedelta(minutes=15 * (i + 1)), i, i + 1, i - 1, i) for i in range(8)]
    done = [o for o in out if o is not None]
    assert [o.end.strftime("%H:%M") for o in done] == ["01:00", "02:00"]
    assert done[0].open == 0 and done[0].close == 3 and done[0].high == 4 and done[0].low == -1
    assert out[0] is None and out[2] is None   # nothing before the hour completes


def test_hurst_exponent_regimes():
    rng = np.random.default_rng(0)
    walk = np.cumsum(rng.normal(0, 1, 2000))
    # Persistent: each step tends to repeat the last one (AR(1) increments).
    steps = np.zeros(2000)
    for i in range(1, 2000):
        steps[i] = 0.7 * steps[i - 1] + rng.normal()
    trend = np.cumsum(steps)
    revert = rng.normal(0, 1, 2000)  # white noise around a level
    assert abs(hurst_exponent(walk) - 0.5) < 0.15
    assert hurst_exponent(trend) > 0.6
    assert hurst_exponent(revert) < 0.2


def test_mtf_pullback_needs_htf_trend():
    s = MTFTrendPullback()
    assert s.htf_trend().name == "FLAT"   # nothing until HTF bars complete
