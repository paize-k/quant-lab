from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from quant_lab.core.data import bars_from_dataframe
from quant_lab.core.strategy import StrategyState
from quant_lab.core.types import Bar, Position, Side, SignalAction
from quant_lab.forex.config import get_pair
from quant_lab.forex.data import add_modeled_spread
from quant_lab.forex.engine import run_backtest
from quant_lab.forex.strategies.vwap_ema import VwapEmaCross

NAS = get_pair("NAS100_USD")
NY = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")


def feed(strat, closes, start=datetime(2024, 3, 5, 9, 35, tzinfo=NY), volume=1.0, track=True):
    """Bars with the given closes (open = previous close, +-1 wicks). Returns all signals."""
    state = StrategyState(equity=100_000)
    out, prev = [], closes[0]
    for i, c in enumerate(closes):
        b = Bar(ts=(start + timedelta(minutes=5 * i)).astimezone(UTC), open=prev, high=max(prev, c) + 1,
                low=min(prev, c) - 1, close=c, volume=volume)
        state.push(b, strat.max_history)
        x = strat.on_bar(b, state)
        if track and x.is_entry:
            state.position = Position(side=Side.LONG if x.action is SignalAction.ENTER_LONG else Side.SHORT,
                                      quantity=1.0, entry_price=c)
        elif track and x.action is SignalAction.EXIT:
            state.position = Position()
        out.append((i, b, x))
        prev = c
    return out


V = list(np.linspace(100, 90, 15)) + list(np.linspace(90, 110, 20)) + list(np.linspace(110, 100, 20))


def test_rejects_bad_params():
    for bad in ({"anchor": "week"}, {"exit": "tp"}, {"stop": "pct"}, {"ema": 1}, {"entry": "x"}):
        with pytest.raises(ValueError):
            VwapEmaCross(**bad)


def test_vwap_is_volume_weighted_ohlc4_from_the_open():
    s = VwapEmaCross()
    feed(s, [100, 102, 104], track=False)
    tp = [(100 + 101 + 99 + 100) / 4, (100 + 103 + 99 + 102) / 4, (102 + 105 + 101 + 104) / 4]
    assert s.vwap == pytest.approx(sum(tp) / 3)


def test_long_on_the_upward_cross_and_exit_on_a_close_below_ema9():
    s = VwapEmaCross(atr_period=3, max_trades=1)
    sig = feed(s, V)
    entries = [(i, x) for i, _, x in sig if x.is_entry]
    exits = [i for i, _, x in sig if x.action is SignalAction.EXIT]
    assert len(entries) == 1
    i, x = entries[0]
    assert x.action is SignalAction.ENTER_LONG and 15 < i < 35        # during the rise
    assert x.stop_loss < sig[i][1].low and x.take_profit is None
    assert exits and exits[0] > 35                                   # rides the rise, exits once it rolls over


def test_max_trades_and_short_side():
    sig = feed(VwapEmaCross(atr_period=3, max_trades=3), V + list(np.linspace(100, 80, 15)))
    acts = [x.action for _, _, x in sig if x.is_entry]
    assert acts[0] is SignalAction.ENTER_LONG and SignalAction.ENTER_SHORT in acts and len(acts) <= 3
    sig = feed(VwapEmaCross(atr_period=3, max_trades=3, sides="long"), V + list(np.linspace(100, 80, 15)))
    assert all(x.action is SignalAction.ENTER_LONG for _, _, x in sig if x.is_entry)


def test_ema_stop_only_tightens():
    s = VwapEmaCross(atr_period=3, exit="ema_stop")
    stops = [x.stop_loss for _, b, x in feed(s, V) if x.action is SignalAction.MODIFY]
    assert stops and all(b > a for a, b in zip(stops, stops[1:]))


def test_random_entries_follow_the_ema_side():
    s = VwapEmaCross(atr_period=3, entry="random", random_p=1.0, max_trades=50)
    state = StrategyState(equity=100_000)
    n, prev = 0, V[0]
    for i, c in enumerate(V):
        b = Bar(ts=(datetime(2024, 3, 5, 9, 35, tzinfo=NY) + timedelta(minutes=5 * i)).astimezone(UTC),
                open=prev, high=max(prev, c) + 1, low=min(prev, c) - 1, close=c)
        state.push(b, s.max_history)
        x = s.on_bar(b, state)
        if x.is_entry:
            n += 1
            assert (x.action is SignalAction.ENTER_LONG) == (s.prev_diff > 0)
        prev = c
    assert n > 10


def test_flat_by_the_close_on_the_engine():
    idx = pd.date_range("2024-03-04 14:35", "2024-03-07 21:00", freq="5min", tz="UTC")
    rng = np.random.default_rng(5)
    c = 18000 + np.cumsum(rng.normal(0, 8, len(idx)))
    o = np.r_[18000, c[:-1]]
    df = pd.DataFrame({"open": o, "high": np.maximum(o, c) + 4, "low": np.minimum(o, c) - 4, "close": c}, index=idx)
    bars = list(bars_from_dataframe(add_modeled_spread(df, NAS), symbol="NAS100_USD"))
    for kw in ({}, {"exit": "ema_stop", "anchor": "extended", "max_trades": 3}):
        res = run_backtest(VwapEmaCross(**kw), bars, NAS)
        assert res.trades
        for t in res.trades:
            assert t.exit_ts.astimezone(NY).date() == t.entry_ts.astimezone(NY).date()
            assert t.exit_ts.astimezone(NY).strftime("%H:%M") <= "16:05"
