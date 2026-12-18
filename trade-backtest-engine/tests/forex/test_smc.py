from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from quant_lab.core.data import bars_from_dataframe
from quant_lab.core.strategy import StrategyState
from quant_lab.core.types import Bar, SignalAction
from quant_lab.forex.config import get_pair
from quant_lab.forex.data import add_modeled_spread
from quant_lab.forex.engine import run_backtest
from quant_lab.forex.strategies.smc import SmcSetups, bearish_confirmation, bullish_confirmation

NAS = get_pair("NAS100_USD")
NY = ZoneInfo("America/New_York")
T0 = datetime(2024, 3, 5, 9, 35, tzinfo=NY)


def run(strat, ohlc, start=T0):
    """Feed (o, h, l, c) rows as 5-minute bars; return [(i, signal)] for entries."""
    state = StrategyState(equity=100_000)
    got = []
    for i, (o, h, l, c) in enumerate(ohlc):
        b = Bar(ts=(start + timedelta(minutes=5 * i)).astimezone(ZoneInfo("UTC")), open=o, high=h, low=l, close=c)
        state.push(b, strat.max_history)
        x = strat.on_bar(b, state)
        if x.is_entry:
            got.append((i, x))
    return got


FLAT = [(100, 101, 99, 100)] * 20                     # ATR = 2


def test_rejects_bad_params():
    for bad in ({"setup": "ob"}, {"level": "weekly"}, {"touches": 1}, {"flip": 2.0}, {"entry_cutoff": "08:00"}):
        with pytest.raises(ValueError):
            SmcSetups(**bad)


def test_confirmation_candles():
    def b(o, h, l, c):
        return Bar(ts=T0, open=o, high=h, low=l, close=c)
    assert bullish_confirmation(b(101, 101.5, 99.5, 100), b(99.8, 101.8, 99.6, 101.5))      # engulfing
    assert bullish_confirmation(b(100, 100, 100, 100), b(100.2, 100.4, 98.0, 100.3))        # hammer
    assert not bullish_confirmation(b(100, 100, 100, 100), b(100.3, 100.4, 99.9, 100.0))
    assert bearish_confirmation(b(99, 101, 98.5, 100), b(100.2, 100.4, 98.2, 98.5))         # engulfing
    assert bearish_confirmation(b(100, 100, 100, 100), b(99.8, 102.0, 99.6, 99.7))          # shooting star


def test_sweep_of_a_swing_low_that_closes_back_inside_buys_with_stop_under_the_wick():
    s = SmcSetups(setup="sweep", level="swing", pivot=2, atr_period=5, rr=2.0)
    rows = FLAT + [(100, 100.5, 97, 98), (98, 99, 98, 99), (99, 100, 98.5, 100), (100, 100.5, 99.5, 100)]
    # bar 20 makes a swing low at 97 (confirmed two bars later); bar 24 sweeps it and closes back above
    rows += [(100, 100.2, 96.0, 98.0)]
    got = run(s, rows)
    assert len(got) == 1
    i, x = got[0]
    assert i == 24 and x.action is SignalAction.ENTER_LONG
    a = s.atr_value
    assert x.stop_loss == pytest.approx(96.0 - 0.1 * a)
    assert x.take_profit == pytest.approx(98.0 + 2 * (98.0 - x.stop_loss))


def test_a_level_is_only_swept_once_and_a_close_below_is_not_a_sweep():
    s = SmcSetups(setup="sweep", level="swing", pivot=2, atr_period=5)
    rows = FLAT + [(100, 100.5, 97, 98), (98, 99, 98, 99), (99, 100, 98.5, 100), (100, 100.5, 99.5, 100)]
    assert run(s, rows + [(100, 100, 95, 96)]) == []                      # closed below: a breakdown, not a sweep
    s = SmcSetups(setup="sweep", level="swing", pivot=2, atr_period=5)
    got = run(s, rows + [(100, 100.2, 96, 98), (98, 98.5, 96.5, 98)])
    assert [i for i, _ in got] == [24]


def test_demand_zone_needs_an_impulse_break_then_a_confirmation_candle_in_the_zone():
    s = SmcSetups(setup="zone", pivot=2, atr_period=5, impulse_atr=2.0, base=2, rr=2.0)
    rows = FLAT[:15] + [(100, 102, 99.5, 101.5), (101.5, 101.6, 100.5, 101), (101, 101.2, 100.4, 100.6),
                        (100.6, 100.9, 100.2, 100.5), (100.5, 100.8, 100.3, 100.6)]   # swing high 102 at bar 15
    rows += [(100.6, 106, 100.5, 105.5)]                                   # bar 20: impulse closes above 102
    rows += [(105.5, 105.6, 103, 103.2), (103.2, 103.3, 101.0, 101.2)]     # drifts back into the base zone
    rows += [(100.8, 101.0, 99.9, 100.95)]                                 # bar 23: hammer in the zone
    got = run(s, rows)
    assert len(got) == 1
    i, x = got[0]
    assert i == 23 and x.action is SignalAction.ENTER_LONG
    zone_lo = min(r[2] for r in rows[18:20])
    assert x.stop_loss == pytest.approx(zone_lo - 0.1 * s.atr_value)


def test_break_and_retest_of_a_double_top():
    s = SmcSetups(setup="retest", pivot=2, atr_period=5, touches=2, tol_atr=0.25, lookback=40)
    up = [(100, 102, 99.8, 101), (101, 101.2, 100, 100.2), (100.2, 100.5, 99.5, 100)]
    rows = FLAT[:14] + [(100, 100.5, 99.5, 100)] * 2 + up + [(100, 100.5, 99.5, 100)] * 2 + up
    rows += [(100, 100.5, 99.5, 100)] * 2
    rows += [(100, 103, 99.9, 102.8)]                                      # break above the 102 double top
    rows += [(102.8, 103, 102.7, 102.9)]                                   # no retest yet
    rows += [(102.6, 102.7, 101.9, 102.4)]                                 # dips to 102 and closes above: retest
    got = run(s, rows)
    assert len(got) == 1
    i, x = got[0]
    assert i == len(rows) - 1 and x.action is SignalAction.ENTER_LONG
    assert x.stop_loss == pytest.approx(101.9 - 0.1 * s.atr_value)


def test_flip_and_long_only_baselines():
    rows = FLAT + [(100, 100.5, 97, 98), (98, 99, 98, 99), (99, 100, 98.5, 100), (100, 100.5, 99.5, 100),
                   (100, 100.2, 96.0, 98.0)]
    (_, x), = run(SmcSetups(setup="sweep", level="swing", pivot=2, atr_period=5, flip=1.0), rows)
    assert x.action is SignalAction.ENTER_SHORT
    assert x.stop_loss - 98.0 == pytest.approx(98.0 - (96.0 - 0.1 * 2.0), rel=0.2)
    rows_hi = [(o, h, l, c) for o, h, l, c in FLAT] + [(100, 103, 99.5, 102), (102, 102, 101, 101),
                                                       (101, 101.5, 100, 100.5), (100.5, 101, 100, 100.5),
                                                       (100.5, 104, 100, 102)]
    assert run(SmcSetups(setup="sweep", level="swing", pivot=2, atr_period=5, sides="long"), rows_hi) == []


def test_flat_by_the_close_on_real_engine():
    idx = pd.date_range("2024-03-04 14:35", "2024-03-06 21:00", freq="5min", tz="UTC")
    import numpy as np
    rng = np.random.default_rng(3)
    c = 18000 + np.cumsum(rng.normal(0, 8, len(idx)))
    o = np.r_[18000, c[:-1]]
    df = pd.DataFrame({"open": o, "high": np.maximum(o, c) + 4, "low": np.minimum(o, c) - 4, "close": c}, index=idx)
    bars = list(bars_from_dataframe(add_modeled_spread(df, NAS), symbol="NAS100_USD"))
    res = run_backtest(SmcSetups(setup="sweep", level="swing", rr=5.0), bars, NAS)
    assert res.trades
    for t in res.trades:
        assert t.exit_ts.astimezone(NY).date() == t.entry_ts.astimezone(NY).date()
        assert t.exit_ts.astimezone(NY).strftime("%H:%M") <= "16:05"
