"""Gold session breakout: range, entry window, news candles, daily exit, baselines."""

from datetime import date, datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from quant_lab.core.data import bars_from_dataframe
from quant_lab.forex.config import get_pair
from quant_lab.forex.data import add_modeled_spread
from quant_lab.forex.engine import run_backtest
from quant_lab.forex.strategies.gold_session import GoldSessionBreakout

NY = ZoneInfo("America/New_York")


def gold_bars(days=60, seed=3, start=4000.0, vol=9.0):
    """Hourly gold candles (close-labelled, UTC), trading Sunday 18:00 to
    Friday 17:00 New York with the daily 17:00-18:00 break, like OANDA's."""
    rng = np.random.default_rng(seed)
    rows, idx, px = [], [], start
    t = datetime(2025, 1, 5, 19, 0, tzinfo=NY)                   # first close of Sunday's session
    end = t + timedelta(days=days)
    while t < end:
        open_t = t - timedelta(hours=1)
        if open_t.hour != 17 and not (open_t.weekday() == 4 and open_t.hour >= 17) and open_t.weekday() != 5 \
                and not (open_t.weekday() == 6 and open_t.hour < 18):
            o = px
            c = o + rng.normal(0, vol)
            hi, lo = max(o, c) + abs(rng.normal(0, vol / 2)), min(o, c) - abs(rng.normal(0, vol / 2))
            rows.append((o, hi, lo, c))
            idx.append(t.astimezone(timezone.utc))
            px = c
        t += timedelta(hours=1)
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=pd.DatetimeIndex(idx))
    pair = get_pair("XAU_USD")
    return list(bars_from_dataframe(add_modeled_spread(df, pair), symbol="XAU_USD")), pair


@pytest.mark.parametrize("window,first,last", [("london", "05:00", "09:00"), ("ny", "10:00", "13:00")])
def test_one_trade_a_day_inside_the_window_and_flat_by_16(window, first, last):
    bars, pair = gold_bars()
    res = run_backtest(GoldSessionBreakout(window=window), bars, pair)
    assert len(res.trades) >= 15
    days = []
    for t in res.trades:
        e, x = t.entry_ts.astimezone(NY), t.exit_ts.astimezone(NY)
        # the engine stamps fills with the candle's close; the order went in at its open
        assert first <= e.strftime("%H:%M") <= last
        assert x.date() == e.date() and x.strftime("%H:%M") <= "17:00"
        assert x.weekday() < 5
        days.append(e.date())
    assert len(days) == len(set(days))


def test_no_entry_on_the_news_candles():
    bars, pair = gold_bars(days=120)
    for skip, banned in [(("10:00", "14:00"), "10:00"), ((), None)]:
        s = GoldSessionBreakout(window="ny", no_entry_at=skip)
        res = run_backtest(s, bars, pair)
        signal_closes = {(t.entry_ts - timedelta(hours=1)).astimezone(NY).strftime("%H:%M") for t in res.trades}
        if banned:
            assert banned not in signal_closes
        else:
            assert "10:00" in signal_closes                         # it would happen without the rule


def test_stop_and_target_come_from_atr_and_rr():
    s = GoldSessionBreakout(window="london", atr_stop=1.5, rr=3.0)
    bars, pair = gold_bars()
    from quant_lab.core.strategy import StrategyState
    from quant_lab.core.types import SignalAction
    st = StrategyState(equity=100_000.0)
    for b in bars:
        sig = s.on_bar(b, st)
        if sig.action in (SignalAction.ENTER_LONG, SignalAction.ENTER_SHORT):
            dist = abs(b.close - sig.stop_loss)
            assert dist == pytest.approx(1.5 * s.atr.value)
            assert abs(sig.take_profit - b.close) == pytest.approx(3.0 * dist)
            assert (sig.action is SignalAction.ENTER_LONG) == (b.close > s.hi)
            break
    else:
        pytest.fail("no entry")


def test_baselines_long_and_flip():
    bars, pair = gold_bars()
    base = run_backtest(GoldSessionBreakout(), bars, pair).trades
    longs = run_backtest(GoldSessionBreakout(mode="long"), bars, pair).trades
    fade = run_backtest(GoldSessionBreakout(flip=1.0), bars, pair).trades
    assert all(t.side > 0 for t in longs)
    assert [t.entry_ts for t in fade] == [t.entry_ts for t in base]          # same days, mirrored
    assert [t.side for t in fade] == [-t.side for t in base]


def test_bad_params():
    with pytest.raises(ValueError):
        GoldSessionBreakout(window="tokyo")
    with pytest.raises(ValueError):
        GoldSessionBreakout(window="ny", exit_time="11:00")
    with pytest.raises(ValueError):
        GoldSessionBreakout(mode="short")


def test_trading_day_rolls_at_17_new_york():
    s = GoldSessionBreakout()
    fri_16 = datetime(2025, 1, 10, 16, 0, tzinfo=NY)
    sun_19 = datetime(2025, 1, 12, 19, 0, tzinfo=NY)
    assert s.trading_day(fri_16) == date(2025, 1, 10)
    assert s.trading_day(sun_19) == date(2025, 1, 13)            # Sunday evening belongs to Monday
