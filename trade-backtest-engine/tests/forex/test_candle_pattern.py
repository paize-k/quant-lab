import numpy as np
import pandas as pd
import pytest

from quant_lab.forex import candle_pattern as C


def hourly(rows, start="2024-03-05 01:00", spread=0.0):
    """rows of (open, high, low, close); close-labelled hourly UTC bars."""
    idx = pd.date_range(pd.Timestamp(start, tz="UTC"), periods=len(rows), freq="1h")
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=idx, dtype=float)
    for k in ("open", "high", "low", "close"):
        df[f"bid_{k}"], df[f"ask_{k}"] = df[k] - spread / 2, df[k] + spread / 2
    return df


def test_ranks_use_only_previous_bars():
    r = C.ranks(np.array([1.0, 2.0, 3.0, 0.5, 10.0]), 3)
    assert np.isnan(r[:3]).all()
    assert r[3] == 0.0                                   # 0.5 vs [1, 2, 3]
    assert r[4] == 1.0                                   # 10 vs [2, 3, 0.5]


def test_signal_needs_green_big_body_long_upper_no_lower_wick():
    base = [(100, 100.6, 99.4, 100.2), (100.2, 100.7, 99.7, 100.0)] * 5     # small bodies, both wicks
    hit = (100, 102.2, 99.99, 101.5)                     # green, body 1.5, upper 0.7, lower 0.01
    red = (101.5, 102.2, 99.99, 100)                     # same shape but red
    df = hourly(base + [hit] + base[:2] + [red])
    sig = C.signals(df, 0.8, 0.2, lookback=10)
    assert list(sig) == [10]


def test_trade_buys_next_open_ask_and_sells_bid_close():
    df = hourly([(1.0, 1.0, 1.0, 1.0)] * 3 + [(1.1, 1.2, 1.1, 1.15)], spread=0.0002)
    t = C.trades(df, np.array([2]), hold=1)
    assert len(t) == 1
    assert t["bps_mid"].iloc[0] == pytest.approx((1.15 - 1.1) / 1.1 * 1e4)
    assert t["bps_net"].iloc[0] == pytest.approx((1.15 - 0.0001 - 1.1 - 0.0001) / 1.1 * 1e4)
    s = C.trades(df, np.array([2]), hold=1, side=-1)
    assert s["bps_mid"].iloc[0] == pytest.approx(-t["bps_mid"].iloc[0])


def test_gaps_and_rollover_hours_are_skipped():
    df = hourly([(1, 1, 1, 1)] * 6)
    df.index = df.index[:3].append(df.index[3:] + pd.Timedelta(hours=48))      # weekend gap after bar 2
    assert len(C.trades(df, np.array([2]), hold=1)) == 0
    assert len(C.trades(df, np.array([0]), hold=2)) == 1
    # January: New York = UTC-5, so a bar opening 22:00 UTC opens 17:00 New York
    df = hourly([(1, 1, 1, 1)] * 4, start="2024-01-10 21:00")   # bar 1 opens 21:00 UTC = 16:00 NY
    assert len(C.trades(df, np.array([0]), hold=1)) == 1
    assert len(C.trades(df, np.array([1]), hold=1)) == 0       # next bar opens 17:00 NY
    assert len(C.trades(df, np.array([1]), hold=1, rollover=False)) == 1


def test_same_hour_random_keeps_hours():
    df = hourly([(1, 1, 1, 1)] * 72)
    rng = np.random.default_rng(0)
    sig = np.array([5, 30, 50])
    rs = C.same_hour_random(df, sig, rng)
    hrs = df.index.hour.to_numpy()
    assert sorted(hrs[rs]) == sorted(hrs[sig])
