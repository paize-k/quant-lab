from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from quant_lab.core.data import bars_from_dataframe
from quant_lab.core.strategy import StrategyState
from quant_lab.core.types import SignalAction
from quant_lab.forex.config import get_pair
from quant_lab.forex.data import add_modeled_spread
from quant_lab.forex.engine import run_backtest
from quant_lab.forex.strategies.hvn_break import HVNFailedBreak, hvn_levels

NAS = get_pair("NAS100_USD")
NY = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")


def slots(day: datetime):
    """Close times of the 5-minute bars 09:35 .. 16:30 New York (after-hours bars past 16:00)."""
    t = datetime(day.year, day.month, day.day, 9, 35, tzinfo=NY)
    while t <= datetime(day.year, day.month, day.day, 16, 30, tzinfo=NY):
        yield t
        t += timedelta(minutes=5)


def build_day(day, rows_fn):
    rows, idx = [], []
    for i, t in enumerate(slots(day)):
        rows.append(rows_fn(i, t))
        idx.append(t.astimezone(UTC))
    return rows, idx


def balance_day(i, t):
    """Morning: tight two-way trade at 20000 on heavy volume (the HVN).
    Afternoon: a jump to 20040 on light volume."""
    if t.hour < 12:
        return (20000.0, 20002.0, 19998.0, 20000.0, 1000.0)
    return (20040.0, 20042.0, 20038.0, 20040.0, 10.0)


def rejection_day(i, t):
    """Sits at 19980, then at 11:00 a bar spikes to 20005 and closes 19992."""
    if t.strftime("%H:%M") == "11:00":
        return (19990.0, 20005.0, 19989.0, 19992.0, 50.0)
    return (19980.0, 19982.0, 19978.0, 19980.0, 50.0)


def bars(days):
    rows, idx = [], []
    for d, fn in days:
        r, i = build_day(d, fn)
        rows += r
        idx += i
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"], index=pd.DatetimeIndex(idx))
    return list(bars_from_dataframe(add_modeled_spread(df, NAS), symbol="NAS100_USD"))


D = [datetime(2024, 3, d) for d in (4, 5, 6)]
SETUP = [(D[0], balance_day), (D[1], balance_day), (D[2], rejection_day)]


def run_signals(strat, bs):
    state = StrategyState(equity=100_000)
    out = []
    for b in bs:
        state.push(b, strat.max_history)
        out.append((b, strat.on_bar(b, state)))
    return out


def test_hvn_levels_picks_biggest_separated_peaks():
    vol = {0: 1, 1: 5, 2: 9, 3: 5, 4: 1, 5: 1, 6: 2, 7: 4, 8: 2, 9: 1, 20: 7}
    lv = hvn_levels(vol, 1.0, top_k=2, min_sep_bins=3, smooth=0)
    assert lv == [2.5, 20.5]
    assert hvn_levels(vol, 1.0, top_k=5, min_sep_bins=3, smooth=0) == [2.5, 7.5, 20.5]
    assert hvn_levels({}, 1.0, 3) == []


def test_rejects_bad_params():
    with pytest.raises(ValueError):
        HVNFailedBreak(profile="weekly")
    with pytest.raises(ValueError):
        HVNFailedBreak(wick_frac=1.0)


def test_prev_profile_short_on_failed_break_above_hvn():
    s = HVNFailedBreak(atr_period=2, top_k=1, wick_frac=0.5)
    sigs = run_signals(s, bars(SETUP))
    entries = [(b, x) for b, x in sigs if x.is_entry]
    assert len(entries) == 1
    b, x = entries[0]
    assert b.ts.astimezone(NY).strftime("%H:%M") == "11:00"
    assert x.action is SignalAction.ENTER_SHORT
    assert s.levels and abs(s.levels[0] - 20000) < 2 * s.prev_bin
    assert x.stop_loss == pytest.approx(20005 + 0.02 * s.atr_value)
    dist = x.stop_loss - b.close
    assert x.take_profit == pytest.approx(b.close - 2.0 * dist)


def test_small_wick_or_flip():
    assert not any(x.is_entry for _, x in run_signals(HVNFailedBreak(atr_period=2, top_k=1, wick_frac=0.9), bars(SETUP)))
    got = [x.action for _, x in run_signals(HVNFailedBreak(atr_period=2, top_k=1, flip=1.0), bars(SETUP)) if x.is_entry]
    assert got == [SignalAction.ENTER_LONG]


def test_random_levels_sit_inside_previous_range():
    s = HVNFailedBreak(atr_period=2, profile="random", top_k=4, seed=3)
    run_signals(s, bars(SETUP))
    assert len(s.levels) == 4
    lo, hi = s.prev_range
    assert all(lo <= l <= hi for l in s.levels)


def test_developing_profile_waits_and_is_causal():
    s = HVNFailedBreak(atr_period=2, profile="developing", min_dev_bars=12)
    state = StrategyState(equity=100_000)
    for b in bars(SETUP[:2] + [(D[2], balance_day)]):
        state.push(b, s.max_history)
        s.on_bar(b, state)
        if s.day == D[2].date() and s.sess_bars <= 12:
            assert s.levels == []                     # not enough of today's session yet
    assert s.levels and abs(s.levels[0] - 20000) < 2 * s.bin


def test_flat_by_the_close():
    res = run_backtest(HVNFailedBreak(atr_period=2, top_k=1, rr=50.0), bars(SETUP + [(datetime(2024, 3, 7), rejection_day)]), NAS)
    assert res.trades
    for t in res.trades:
        assert t.exit_ts.astimezone(NY).date() == t.entry_ts.astimezone(NY).date()
        assert t.exit_ts.astimezone(NY).strftime("%H:%M") <= "16:05"
