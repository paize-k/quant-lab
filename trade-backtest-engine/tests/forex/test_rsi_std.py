import numpy as np
import pandas as pd
import pytest

from quant_lab.forex import rsi_std as R


def frame(closes, spread=0.2, wick=0.05):
    c = np.asarray(closes, float)
    o = np.r_[c[0], c[:-1]]
    h, l = np.maximum(o, c) + wick, np.minimum(o, c) - wick  # noqa: E741
    idx = pd.date_range("2024-03-04 08:01", periods=len(c), freq="1min", tz="UTC")
    df = pd.DataFrame({"open": o, "high": h, "low": l, "close": c}, index=idx)
    for f in ("open", "high", "low", "close"):
        df[f"bid_{f}"], df[f"ask_{f}"] = df[f] - spread / 2, df[f] + spread / 2
    return df


def test_rsi_bounds_and_direction():
    up = R.rsi(pd.Series(np.arange(50.0)))
    assert up.iloc[-1] == pytest.approx(100.0)
    zig = R.rsi(pd.Series(np.tile([1.0, 2.0], 50)))
    assert 40 < zig.iloc[-1] < 60


def test_buy_needs_cross_and_rising_std():
    # flat noise, then a steady climb: RSI crosses 70 while the spread of prices widens
    rng = np.random.default_rng(0)
    c = np.r_[100 + rng.normal(0, 0.05, 60), 100 + np.cumsum(np.full(15, 0.5))]
    sig = R.signals(frame(c), level=70, std_n=20)
    first = int(np.flatnonzero(sig)[0])
    assert sig[first] == 1 and first >= 60
    # the same climb without the STD filter is still a buy
    assert R.signals(frame(c), level=70, std_n=20, use_std=False)[first] == 1


def test_sell_is_the_mirror():
    rng = np.random.default_rng(1)
    c = np.r_[100 + rng.normal(0, 0.05, 60), 100 - np.cumsum(np.full(15, 0.5))]
    sig = R.signals(frame(c), level=70, std_n=20)
    assert sig[np.flatnonzero(sig)[0]] == -1


def test_simulate_fills_at_ask_and_hits_target():
    c = np.r_[np.full(20, 100.0), 100.0, np.linspace(100.2, 104, 10)]
    df = frame(c)
    b = R.Book.from_frame(df, 1)
    sig = np.zeros(len(c), dtype=np.int64)
    sig[20] = 1
    t = R.simulate(b, sig, stop_price=2.0, rr=1.5)
    assert t.e[0] == 21
    fill = df["ask_open"].iloc[21]
    assert fill == pytest.approx(100.1)
    # target 100.1 + 3 = 103.1, reached on the bid side
    assert t.r_net[0] == pytest.approx(1.5)
    assert t.r_mid[0] == pytest.approx(1.5)


def test_simulate_stop_first_and_one_at_a_time():
    c = np.r_[np.full(20, 100.0), 100.0, 100.0, 100.0]
    df = frame(c)
    df.iloc[22, df.columns.get_loc("bid_low")] = 90.0
    df.iloc[22, df.columns.get_loc("bid_high")] = 110.0
    b = R.Book.from_frame(df, 1)
    sig = np.zeros(len(c), dtype=np.int64)
    sig[20] = sig[21] = 1
    t = R.simulate(b, sig, stop_price=2.0, rr=1.5)
    assert len(t) == 1                       # the second signal comes while the first trade is open
    assert t.r_net[0] == pytest.approx(-1.0)  # stop and target on one bar: a loss


def test_daily_limit_stops_the_day():
    c = np.full(40, 100.0)
    df = frame(c)
    b = R.Book.from_frame(df, 1)
    t = R.Trades(np.array([1, 5, 9]), np.array([2, 6, 10]), np.array([3, 7, 11]), np.array([1, 1, 1]),
                 np.array([6.0, 6.0, 6.0]), np.array([-1.0, -1.0, 1.5]), np.array([-1.0, -1.0, 1.5]))
    # 0.03 lots = 3 oz: each loss is $18; the second takes the day to -$36, so the win never happens
    day = R.daily_dollars(b, t, 0.03, day_limit=25.0)
    assert day.iloc[0] == pytest.approx(-36.0)
    assert R.daily_dollars(b, t, 0.03).iloc[0] == pytest.approx(-36.0 + 27.0)
