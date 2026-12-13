import numpy as np
import pandas as pd

from quant_lab.forex import overnight_breakout as OB


def _day(path_after, night_lo=100.0, night_hi=110.0, first=(105.0, 109.5, 104.5, 109.0), spread=0.0,
         date="2024-03-05"):
    """One UTC day of M5 bars (close-labelled): flat overnight range, a 06:00
    candle, then ``path_after`` as (open, high, low, close) bars from 06:05."""
    opens = pd.date_range(f"{date} 00:00", periods=72, freq="5min", tz="UTC")
    rows = []
    for i, _ in enumerate(opens):
        hi = night_hi if i == 10 else night_lo + 6
        lo = night_lo if i == 20 else night_lo + 4
        rows.append((night_lo + 5, hi, lo, night_lo + 5))
    rows.append(first)
    rows += list(path_after)
    idx = pd.date_range(f"{date} 00:05", periods=len(rows), freq="5min", tz="UTC")
    df = pd.DataFrame(rows, index=idx, columns=["open", "high", "low", "close"])
    for k in ("open", "high", "low", "close"):
        df[f"bid_{k}"] = df[k] - spread / 2
        df[f"ask_{k}"] = df[k] + spread / 2
    return df


def test_long_setup_fills_at_range_high_and_hits_3r():
    # W = 10, stop 0.75 * 10 = 7.5, target 22.5 above the 110 fill
    df = _day([(109.5, 111.0, 109.0, 110.5), (110.5, 120.0, 110.0, 119.0), (119.0, 133.0, 118.0, 132.0)])
    days = OB.build_days(df)
    t = days.table
    assert len(t) == 1 and t["W"].iat[0] == 10 and t["d"].iat[0] == 1
    assert abs(t["pos"].iat[0] - 0.9) < 1e-9 and t["inside"].iat[0]
    res = OB.simulate(df, days, t["d"].to_numpy(), sl=0.75)
    assert res["filled"].iat[0]
    assert abs(res["r_mid"].iat[0] - 3.0) < 1e-9


def test_stop_first_and_spread_cost():
    df = _day([(109.5, 111.0, 109.0, 110.5), (110.5, 140.0, 100.0, 120.0)], spread=0.5)
    days = OB.build_days(df)
    res = OB.simulate(df, days, days.table["d"].to_numpy(), sl=0.75)
    # same bar touches stop and target: counted as the stop; at mid exactly -1R
    assert abs(res["r_mid"].iat[0] + 1.0) < 1e-9
    assert abs(res["r_net"].iat[0] + 1.0) < 1e-9


def test_spread_stops_a_target_the_mid_price_reaches():
    # mid touches the 132.5 target exactly; the bid (what a long sells at) stays 0.25 short
    df = _day([(109.5, 111.0, 109.0, 110.5), (110.5, 132.5, 110.0, 131.0)], spread=0.5)
    days = OB.build_days(df)
    res = OB.simulate(df, days, days.table["d"].to_numpy(), sl=0.75)
    assert abs(res["r_mid"].iat[0] - 3.0) < 1e-9
    assert res["r_net"].iat[0] < 3.0


def test_lock_moves_stop_to_plus_one_r():
    # fill 110, dist 7.5: +2R = 125 touched, then back down through 117.5 (+1R)
    df = _day([(109.5, 111.0, 109.0, 110.5), (110.5, 126.0, 110.2, 124.0), (124.0, 124.5, 112.0, 113.0)])
    days = OB.build_days(df)
    res = OB.simulate(df, days, days.table["d"].to_numpy(), sl=0.75)
    assert abs(res["r_mid"].iat[0] - 1.0) < 1e-9


def test_no_fill_after_expiry_and_no_fill_without_break():
    flat = [(109.0, 109.6, 108.5, 109.0)] * 60          # never reaches 110
    df = _day(flat)
    days = OB.build_days(df)
    res = OB.simulate(df, days, days.table["d"].to_numpy(), sl=0.75)
    assert not res["filled"].iat[0]
    # a break only after 12:00 UTC (bar 72 onwards from 06:05) must not fill
    late = [(109.0, 109.6, 108.5, 109.0)] * 72 + [(109.0, 115.0, 109.0, 114.0)] + [(114.0, 114.5, 113.5, 114.0)] * 5
    df = _day(late)
    days = OB.build_days(df)
    res = OB.simulate(df, days, days.table["d"].to_numpy(), sl=0.75)
    assert not res["filled"].iat[0]


def test_filters():
    df = _day([(109.5, 111.0, 109.0, 110.5)])
    days = OB.build_days(df)
    t = days.table
    t["prev_close"] = [np.nan]
    # typical range needs 20 earlier days, so the range filter rejects a lone day
    assert not OB.mask(days, 0.3, 3.4, 61, 0.82).any()
