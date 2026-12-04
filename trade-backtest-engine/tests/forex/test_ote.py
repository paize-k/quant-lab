from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from quant_lab.core.data import bars_from_dataframe
from quant_lab.core.strategy import StrategyState
from quant_lab.core.types import OrderType, SignalAction
from quant_lab.forex.config import get_pair
from quant_lab.forex.data import add_modeled_spread
from quant_lab.forex.engine import run_backtest
from quant_lab.forex.strategies.ote import OTEPullback

NAS = get_pair("NAS100_USD")
NY = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")

# Day 3 closes, one per 5-minute bar from 09:35. Each bar: open = previous
# close, high = close + 1, low = close - 1.
#   swing high H0 (20011) -> swing low L (19989) -> new swing high H (20031,
#   above H0: structure broken) -> pullback to 19998 (fills the buy limit at
#   20031 - 0.705 x 42 = 20001.39) -> rally to the target at H.
UP = [20000, 20005, 20010, 20005, 20000, 19995, 19990, 19995, 20000, 20010, 20020, 20030,
      20025, 20020, 20010, 19998, 20010, 20020, 20032]
H_BAR = 11            # index of the bar that makes H
NO_BOS = [min(c, 20007) if i >= 9 else c for i, c in enumerate(UP)]   # second high below H0


def slots(day):
    t = datetime(day.year, day.month, day.day, 9, 35, tzinfo=NY)
    while t <= datetime(day.year, day.month, day.day, 16, 30, tzinfo=NY):
        yield t
        t += timedelta(minutes=5)


def quiet_day(day, level=20000.0, width=20.0):
    return [((level, level + width / 2, level - width / 2, level), t) for t in slots(day)]


def path_day(day, closes):
    out, prev = [], closes[0]
    for i, t in enumerate(slots(day)):
        c = float(closes[i]) if i < len(closes) else float(closes[-1])
        out.append(((prev, max(prev, c) + 1, min(prev, c) - 1, c), t))
        prev = c
    return out


def bars(day3_closes, extra_days=()):
    D = [datetime(2024, 3, d) for d in (4, 5, 6)]
    rows = quiet_day(D[0]) + quiet_day(D[1]) + path_day(D[2], day3_closes)
    for d, cl in extra_days:
        rows += path_day(d, cl)
    df = pd.DataFrame([r for r, _ in rows], columns=["open", "high", "low", "close"],
                      index=pd.DatetimeIndex([t.astimezone(UTC) for _, t in rows]))
    df["volume"] = 100.0
    return list(bars_from_dataframe(add_modeled_spread(df, NAS), symbol="NAS100_USD"))


def run_signals(strat, bs):
    state = StrategyState(equity=100_000)
    out = []
    for b in bs:
        state.push(b, strat.max_history)
        out.append((b, strat.on_bar(b, state)))
    return out


def first_entry(strat, closes=UP):
    for b, x in run_signals(strat, bars(closes)):
        if x.is_entry:
            return b, x
    return None, None


def test_rejects_bad_params():
    for bad in ({"fib": 1.2}, {"target": "moon"}, {"sides": "short"}, {"pivot": 0}, {"flip": 2.0}):
        with pytest.raises(ValueError):
            OTEPullback(**bad)


def test_bullish_setup_waits_for_confirmation_then_rests_a_limit_in_the_zone():
    s = OTEPullback(pivot=2, atr_period=2)
    b, x = first_entry(s)
    assert x is not None
    # H is confirmed 2 bars after it is made, not before
    assert b.ts.astimezone(NY) == datetime(2024, 3, 6, 9, 35, tzinfo=NY) + timedelta(minutes=5 * (H_BAR + 2))
    leg = 20031 - 19989
    assert x.action is SignalAction.ENTER_LONG and x.order_type is OrderType.LIMIT
    assert x.entry_price == pytest.approx(20031 - 0.705 * leg)
    assert x.stop_loss == pytest.approx(19989 - 0.02 * s.atr_value)
    assert x.take_profit == pytest.approx(20031)


def test_extension_target_and_no_setup_without_a_structure_break():
    _, x = first_entry(OTEPullback(pivot=2, atr_period=2, target="ext"))
    assert x.take_profit == pytest.approx(20031 + 0.27 * 42)
    assert first_entry(OTEPullback(pivot=2, atr_period=2), NO_BOS) == (None, None)


def test_random_depth_and_flip_baselines():
    _, x = first_entry(OTEPullback(pivot=2, atr_period=2, fib="random", seed=5))
    depth = (20031 - x.entry_price) / 42
    assert 0.3 <= depth <= 0.9
    _, y = first_entry(OTEPullback(pivot=2, atr_period=2, flip=1.0))
    assert y.action is SignalAction.ENTER_SHORT and y.order_type is OrderType.STOP
    e = 20031 - 0.705 * 42
    assert y.entry_price == pytest.approx(e)
    assert y.take_profit == pytest.approx(e - (20031 - e))


def test_backtest_fills_at_the_limit_and_hits_the_target_then_is_flat_by_the_close():
    s = OTEPullback(pivot=2, atr_period=2)
    res = run_backtest(s, bars(UP, [(datetime(2024, 3, 7), UP)]), NAS)
    assert len(res.trades) == 2
    t = res.trades[0]
    assert t.entry_price == pytest.approx(20031 - 0.705 * 42, abs=0.1)
    assert t.exit_price >= 20031 - 1
    for t in res.trades:
        assert t.exit_ts.astimezone(NY).date() == t.entry_ts.astimezone(NY).date()
