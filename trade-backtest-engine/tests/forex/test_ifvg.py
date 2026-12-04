from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from quant_lab.core.data import bars_from_dataframe
from quant_lab.core.strategy import StrategyState
from quant_lab.core.types import OrderType, SignalAction
from quant_lab.forex.config import get_pair
from quant_lab.forex.data import add_modeled_spread
from quant_lab.forex.engine import run_backtest
from quant_lab.forex.strategies.ifvg import IFVG

EUR = get_pair("EUR_USD")
UTC = timezone.utc


def frame(ohlc, start=datetime(2024, 1, 2, tzinfo=UTC)):
    idx = pd.DatetimeIndex([start + timedelta(hours=i + 1) for i in range(len(ohlc))])
    df = pd.DataFrame(ohlc, columns=["open", "high", "low", "close"], index=idx)
    return add_modeled_spread(df, EUR)


def flat(n, px=1.1000):
    return [(px, px + 0.0010, px - 0.0010, px)] * n


def bearish_gap_then_reclaim():
    """20 quiet bars (ATR ~ 20 pips), a fast drop that leaves a bearish FVG
    between 1.0990 (c1 low) and 1.0960 (c3 high), then a candle closing back
    above 1.0990: a bullish inversion."""
    rows = flat(20)
    rows += [(1.1000, 1.1005, 1.0990, 1.0992),   # c1: low 1.0990
             (1.0992, 1.0993, 1.0950, 1.0955),   # c2: big down candle
             (1.0955, 1.0960, 1.0940, 1.0945),   # c3: high 1.0960 < c1 low -> bearish FVG
             (1.0945, 1.0970, 1.0940, 1.0965),   # back into the gap
             (1.0965, 1.1010, 1.0960, 1.1005)]   # closes above 1.0990: inversion -> long
    return rows


def signals(strat, rows):
    state = StrategyState(equity=100_000)
    out = []
    for bar in bars_from_dataframe(frame(rows), symbol="EUR_USD"):
        state.push(bar, strat.max_history)
        out.append(strat.on_bar(bar, state))
    return out


def test_rejects_bad_params():
    with pytest.raises(ValueError):
        IFVG(entry="limit")
    with pytest.raises(ValueError):
        IFVG(rr=0)
    with pytest.raises(ValueError):
        IFVG(flip=1.5)


def test_inversion_of_bearish_gap_goes_long_with_stop_below_gap():
    s = IFVG(min_gap_atr=0.5, stop_buffer_atr=0.0, min_stop_atr=0.0, rr=2.0)
    sig = signals(s, bearish_gap_then_reclaim())
    assert all(x.action is SignalAction.HOLD for x in sig[:-1])
    last = sig[-1]
    assert last.action is SignalAction.ENTER_LONG and last.order_type is OrderType.MARKET
    assert last.stop_loss == pytest.approx(1.0960)                   # far edge of the gap
    assert last.take_profit == pytest.approx(1.1005 + 2 * (1.1005 - 1.0960))


def test_small_gap_is_ignored():
    s = IFVG(min_gap_atr=5.0)
    assert all(x.action is SignalAction.HOLD for x in signals(s, bearish_gap_then_reclaim()))


def test_gap_expires_after_max_age():
    rows = bearish_gap_then_reclaim()
    rows = rows[:-1] + flat(5, 1.0950) + rows[-1:]
    s = IFVG(min_gap_atr=0.5, max_age=3)
    assert all(x.action is SignalAction.HOLD for x in signals(s, rows))


def test_flip_one_mirrors_the_trade():
    s = IFVG(min_gap_atr=0.5, stop_buffer_atr=0.0, min_stop_atr=0.0, rr=2.0, flip=1.0)
    last = signals(s, bearish_gap_then_reclaim())[-1]
    assert last.action is SignalAction.ENTER_SHORT
    assert last.stop_loss == pytest.approx(1.1005 + (1.1005 - 1.0960))
    assert last.take_profit == pytest.approx(1.1005 - 2 * (1.1005 - 1.0960))


def test_retest_mode_rests_a_limit_at_the_gap_top():
    rows = bearish_gap_then_reclaim() + [(1.1005, 1.1015, 1.1000, 1.1010)]
    s = IFVG(min_gap_atr=0.5, entry="retest", stop_buffer_atr=0.0, min_stop_atr=0.0)
    sig = signals(s, rows)
    assert sig[-1].action is SignalAction.ENTER_LONG
    assert sig[-1].order_type is OrderType.LIMIT and sig[-1].entry_price == pytest.approx(1.0990)


def test_killzone_filter_blocks_signals_outside_sessions():
    # bars close at 01:00 ... 25:00 UTC: the inversion candle closes at 01:00 next day, outside killzones
    s = IFVG(min_gap_atr=0.5, killzones=True)
    assert all(x.action is SignalAction.HOLD for x in signals(s, bearish_gap_then_reclaim()))


def test_runs_in_the_engine_and_closes_on_time_exit():
    rows = bearish_gap_then_reclaim() + flat(60, 1.1006)
    res = run_backtest(IFVG(min_gap_atr=0.5, rr=10.0, max_hold=5), list(bars_from_dataframe(frame(rows), symbol="EUR_USD")), EUR)
    assert len(res.trades) == 1
    t = res.trades[0]
    assert t.side == 1 and t.exit_reason == "signal"
