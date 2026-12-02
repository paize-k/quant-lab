from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from quant_lab.core.data import bars_from_dataframe
from quant_lab.core.strategy import StrategyState
from quant_lab.core.types import Position, Side, SignalAction
from quant_lab.forex.config import ROLLOVER, get_pair
from quant_lab.forex.data import add_modeled_spread
from quant_lab.forex.engine import run_backtest
from quant_lab.forex.strategies import DonchianTrend

EUR = get_pair("EUR_USD")
UTC = timezone.utc


def h4_frame(closes, start=datetime(2024, 1, 1, tzinfo=UTC)):
    """H4 candles closing at 04:00, 08:00, ... 00:00 UTC, weekends included for simplicity."""
    idx = pd.DatetimeIndex([start + timedelta(hours=4 * (i + 1)) for i in range(len(closes))])
    c = np.asarray(closes, dtype=float)
    o = np.r_[c[0], c[:-1]]
    df = pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.0003, "low": np.minimum(o, c) - 0.0003,
                       "close": c}, index=idx)
    return add_modeled_spread(df, EUR)


def bars_of(df):
    return list(bars_from_dataframe(df, symbol="EUR_USD"))


def test_rejects_bad_params():
    with pytest.raises(ValueError):
        DonchianTrend(entry_channel=10, exit_channel=20)
    with pytest.raises(ValueError):
        DonchianTrend(signal_minutes=7 * 60)


def test_catches_a_trend_and_rides_it():
    flat = 1.10 + 0.002 * np.sin(np.arange(6 * 120) / 5)          # 120 days of chop
    up = flat[-1] + np.linspace(0, 0.08, 6 * 60)                     # then an 800-pip rally
    res = run_backtest(DonchianTrend(trend_ema=50), bars_of(h4_frame(np.r_[flat, up])), EUR)
    longs = [t for t in res.trades if t.side > 0]
    assert longs, "should buy the breakout"
    assert max(t.net_pnl for t in longs) > 0
    assert max(t.r_multiple for t in longs) > 3, "trend trades should run well past the initial risk"


def test_signals_only_on_daily_close_and_never_in_rollover():
    rng = np.random.default_rng(3)
    closes = 1.10 * np.exp(np.cumsum(rng.normal(0.0002, 0.003, 6 * 400)))
    res = run_backtest(DonchianTrend(), bars_of(h4_frame(closes)), EUR)
    assert res.trades
    for t in res.trades:
        signal_bar = t.entry_ts - timedelta(hours=4)  # entry fills at the open of the next H4 bar
        assert signal_bar.hour == 0 and signal_bar.minute == 0
        assert not ROLLOVER.contains(signal_bar)


def test_trailing_stop_never_loosens():
    s = DonchianTrend(signal_minutes=240, entry_channel=5, exit_channel=3, trend_ema=0)
    state = StrategyState(equity=100_000.0)
    path = np.r_[1.10 + 0.001 * np.arange(30), 1.129 - 0.001 * np.arange(20)]  # up, then down
    bars = bars_of(h4_frame(path))
    stop = 1.0
    for b in bars:
        state.position = Position(side=Side.LONG, quantity=1000, entry_price=1.10, stop_loss=stop)
        sig = s.on_bar(b, state)
        if sig.action is SignalAction.MODIFY:
            assert sig.stop_loss > stop
            stop = sig.stop_loss
    assert stop > 1.0
