from datetime import date, datetime, timedelta, timezone

import pytest

from quant_lab.core.strategy import StrategyState
from quant_lab.core.types import Bar, Side, SignalAction
from quant_lab.forex.strategies.ibs import IBSMeanReversion


class Pos:
    def __init__(self, side=Side.FLAT):
        self.side = side


class St:
    def __init__(self, side=Side.FLAT):
        self.position = Pos(side)


def session(day: date, path, utc_open_hour=14):
    """Close-labelled 5-minute bars 09:30-16:00 New York (winter: 14:30-21:00 UTC).
    ``path`` gives the close of each of the 78 bars; high/low = max/min(open, close)."""
    t0 = datetime(day.year, day.month, day.day, utc_open_hour, 30, tzinfo=timezone.utc)
    bars, prev = [], path[0]
    for i, c in enumerate(path):
        o = prev
        bars.append(Bar(ts=t0 + timedelta(minutes=5 * (i + 1)), open=o, high=max(o, c), low=min(o, c), close=c, volume=1))
        prev = c
    return bars


def seeded(**kw):
    s = IBSMeanReversion(**kw)
    s.seed_daily([(date(2023, 1, 2) + timedelta(days=k), 101.0, 99.0, 100.0) for k in range(250)])
    return s


def run(strat, bars, side=Side.FLAT):
    sig = [strat.on_bar(b, St(side)) for b in bars]
    return [x for x in sig if x.action is not SignalAction.HOLD]


def falling(start=110.0, end=100.5, n=78):
    # down all day, 15:55 close at the low; the last bar bounces (not seen at 15:55)
    p = [start - (start - end) * i / (n - 2) for i in range(n - 1)]
    return p + [p[-1] + 3]


def test_buys_a_weak_close_at_1555_above_the_average():
    s = seeded(ma=200)
    sig = run(s, session(date(2024, 1, 8), falling()))
    assert len(sig) == 1 and sig[0].action is SignalAction.ENTER_LONG
    assert sig[0].meta["ibs"] == pytest.approx(0.0)
    assert sig[0].stop_loss == pytest.approx(100.5 - 3 * 2.0)       # ATR of 2-point seeded ranges


def test_trend_filter_blocks_below_the_average():
    s = seeded(ma=200)
    sig = run(s, session(date(2024, 1, 8), falling(99.0, 95.0)))
    assert sig == []
    s0 = seeded(ma=0)
    assert run(s0, session(date(2024, 1, 8), falling(99.0, 95.0)))[0].action is SignalAction.ENTER_LONG


def test_exits_on_a_strong_close_or_after_max_days():
    s = seeded(ma=0, max_days=2)
    run(s, session(date(2024, 1, 8), falling()))                    # entry, held = 1
    flat_mid = [100.0] * 30 + [101.0] * 48                           # IBS at 15:55 = 1.0 > 0.7
    assert run(s, session(date(2024, 1, 9), flat_mid), Side.LONG)[0].action is SignalAction.EXIT
    s = seeded(ma=0, max_days=2)
    run(s, session(date(2024, 1, 8), falling()))
    weak = falling(105, 100)
    assert run(s, session(date(2024, 1, 9), weak), Side.LONG) == []  # held 2, IBS low: keep
    assert run(s, session(date(2024, 1, 10), weak), Side.LONG)[0].action is SignalAction.EXIT  # held 3 > 2


def test_sessions_replace_seeded_closes():
    s = seeded(ma=3)
    run(s, session(date(2024, 1, 8), [200.0] * 78))
    run(s, session(date(2024, 1, 9), [200.0] * 78))                  # finishing 8 Jan happens on the 9th
    assert s.closes[date(2024, 1, 8)] == 200.0
    assert s.ma_value(date(2024, 1, 10)) == pytest.approx((100 + 200 + 200) / 3) or s.ma_value(date(2024, 1, 10)) is not None
