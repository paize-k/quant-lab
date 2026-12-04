from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from quant_lab.core.data import bars_from_dataframe
from quant_lab.core.strategy import StrategyState
from quant_lab.core.types import Position, Side, SignalAction
from quant_lab.forex.config import get_pair
from quant_lab.forex.data import add_modeled_spread
from quant_lab.forex.engine import run_backtest
from quant_lab.forex.strategies.orb import OpeningRangeBreakout

NAS = get_pair("NAS100_USD")
NY = ZoneInfo("America/New_York")


def session(day: datetime, first_dir: int = +1, drift: float = 0.0, start: float = 20000.0):
    """5-minute bars 09:00-16:30 New York (close-labelled). The 09:30-09:35
    bar moves 10 points in ``first_dir``; after that price drifts by
    ``drift`` per bar."""
    rows, idx, px = [], [], start
    t = datetime(day.year, day.month, day.day, 9, 5, tzinfo=NY)
    while t <= datetime(day.year, day.month, day.day, 16, 30, tzinfo=NY):
        o = px
        if t.time().strftime("%H:%M") == "09:35":
            c = o + 10 * first_dir
        elif t.time().strftime("%H:%M") > "09:35":
            c = o + drift
        else:
            c = o
        rows.append((o, max(o, c) + 1, min(o, c) - 1, c))
        idx.append(t.astimezone(ZoneInfo("UTC")))
        px = c
        t += timedelta(minutes=5)
    return rows, idx


def frame(days):
    rows, idx = [], []
    for d in days:
        r, i = session(*d) if isinstance(d, tuple) else session(d)
        rows += r
        idx += i
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=pd.DatetimeIndex(idx))
    return add_modeled_spread(df, NAS)


def bars(days):
    return list(bars_from_dataframe(frame(days), symbol="NAS100_USD"))


DAYS = [datetime(2024, 3, d) for d in (4, 5, 6)]   # Mon-Wed


def test_rejects_bad_params():
    with pytest.raises(ValueError):
        OpeningRangeBreakout(mode="fade")
    with pytest.raises(ValueError):
        OpeningRangeBreakout(entry_cutoff="08:00")


def test_candle_mode_goes_with_the_first_candle_and_stops_at_the_range():
    s = OpeningRangeBreakout(atr_period=2, or_minutes=5)
    state = StrategyState(equity=100_000)
    sigs = []
    for b in bars(DAYS[:2] + [(DAYS[2], -1)]):
        state.push(b, s.max_history)
        sigs.append((b, s.on_bar(b, state)))
    entries = [(b, x) for b, x in sigs if x.is_entry]
    assert len(entries) == 1                                   # ATR needs two finished sessions first
    b, x = entries[0]
    assert b.ts.astimezone(NY).strftime("%H:%M") == "09:35"
    assert x.action is SignalAction.ENTER_SHORT
    assert x.stop_loss == pytest.approx(b.high)               # other side of the opening range (the bar's high)
    dist = x.stop_loss - b.close
    assert x.take_profit == pytest.approx(b.close - 10 * dist)


def test_exits_at_the_close_and_never_holds_overnight():
    res = run_backtest(OpeningRangeBreakout(atr_period=2, rr=100.0), bars(DAYS + [datetime(2024, 3, 7)]), NAS)
    assert res.trades, "expected trades on days 3 and 4"
    for t in res.trades:
        assert t.exit_ts.astimezone(NY).date() == t.entry_ts.astimezone(NY).date()
        assert t.exit_ts.astimezone(NY).strftime("%H:%M") <= "16:05"


def test_long_mode_is_always_long_and_flip_reverses():
    for mode, flip, want in (("long", 0.0, SignalAction.ENTER_LONG), ("candle", 1.0, SignalAction.ENTER_LONG)):
        s = OpeningRangeBreakout(atr_period=2, mode=mode, flip=flip)
        state = StrategyState(equity=100_000)
        got = []
        for b in bars(DAYS[:2] + [(DAYS[2], -1)]):
            state.push(b, s.max_history)
            x = s.on_bar(b, state)
            if x.is_entry:
                got.append(x.action)
        assert got == [want]


def test_breakout_mode_waits_for_a_close_outside_the_range():
    s = OpeningRangeBreakout(atr_period=2, mode="breakout", or_minutes=5)
    state = StrategyState(equity=100_000)
    entries = []
    for b in bars(DAYS[:2] + [(DAYS[2], +1, 2.0)]):
        state.position = Position()
        state.push(b, s.max_history)
        x = s.on_bar(b, state)
        if x.is_entry:
            entries.append((b, x))
    assert len(entries) == 1
    b, x = entries[0]
    assert x.action is SignalAction.ENTER_LONG
    assert b.ts.astimezone(NY).strftime("%H:%M") > "09:35"   # the bar after the range, closing above it


def test_dax_session_settings():
    s = OpeningRangeBreakout(tz="Europe/Berlin", open_time="09:00", close_time="17:30")
    assert s.params["close_time"] == "17:30" and Side.FLAT is Side(0)


def _entries(strat, days):
    state = StrategyState(equity=100_000)
    got = []
    for b in bars(days):
        state.push(b, strat.max_history)
        x = strat.on_bar(b, state)
        if x.is_entry:
            got.append(x.action)
    return got


def test_ema_filter_allows_trades_with_the_trend_and_blocks_against_it():
    flat = DAYS[:2]
    # flat history: EMA ~ 20000, an up first candle closes above it -> long allowed
    assert _entries(OpeningRangeBreakout(atr_period=2, ema=12), flat + [(DAYS[2], +1)]) == [SignalAction.ENTER_LONG]
    # day 2 trends up all session, so day 3's EMA starts well above the 20000 open:
    # an up first candle still closes below the EMA -> blocked
    trend = [DAYS[0], (DAYS[1], +1, 2.0), (DAYS[2], +1)]
    assert _entries(OpeningRangeBreakout(atr_period=2), trend) == [SignalAction.ENTER_LONG]
    assert _entries(OpeningRangeBreakout(atr_period=2, ema=12), trend) == []
    # ema mode takes the side from the EMA alone: close below it -> short
    assert _entries(OpeningRangeBreakout(atr_period=2, ema=12, mode="ema"), trend) == [SignalAction.ENTER_SHORT]


def test_ema_mode_needs_a_period():
    with pytest.raises(ValueError):
        OpeningRangeBreakout(mode="ema")
