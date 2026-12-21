import numpy as np
import pandas as pd
import pytest

from quant_lab.forex import intraday_mom as M


def bars(start_utc: str, closes, spread=0.0):
    """Close-labelled 5-minute bars; open = previous close."""
    idx = pd.date_range(pd.Timestamp(start_utc, tz="UTC") + pd.Timedelta(minutes=5), periods=len(closes), freq="5min")
    c = np.asarray(closes, float)
    o = np.r_[c[0], c[:-1]]
    df = pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c}, index=idx)
    for k in ("open", "high", "low", "close"):
        df[f"bid_{k}"], df[f"ask_{k}"] = df[k] - spread / 2, df[k] + spread / 2
    return df


def two_days(day2):
    """Day 1 (Tue 5 Mar 2024) flat at 100 from 09:00 to 16:00 NY (14:00-21:00 UTC);
    day 2 (Wed) from 09:00 NY, closes given per 5-minute bar from 09:00."""
    d1 = bars("2024-03-05 14:00", [100.0] * 84, spread=0.02)
    d2 = bars("2024-03-06 14:00", day2, spread=0.02)
    return pd.concat([d1, d2])


def day2_path(open_move, late):
    # 09:00-09:30 flat at 100 (6 bars), at 09:30 open jumps by open_move, flat to 15:30,
    # then 6 bars of +late each to 16:00
    pre = [100.0] * 6
    mid = [100.0 + open_move] * (78 - 6)       # bars ending 09:35 .. 15:30
    last = [100.0 + open_move + late * k for k in range(1, 7)]
    return pre + mid + last


def test_first_half_hour_sets_the_side_and_fills_at_bid_ask():
    df = two_days(day2_path(open_move=1.0, late=0.1))
    t = M.momentum(df, "SPX500_USD", first=30, signal="first")
    assert len(t) == 1
    row = t.iloc[0]
    assert row["side"] == 1
    # entry: open of the 15:30 bar = 101.0, exit: close of the bar ending 16:00 = 101.6
    assert row["bps_mid"] == pytest.approx(0.6 / 101.0 * 1e4)
    assert row["bps_net"] == pytest.approx((101.6 - 0.01 - 101.0 - 0.01) / 101.0 * 1e4)
    f = M.momentum(df, "SPX500_USD", first=30, signal="first", mode="fade").iloc[0]
    assert f["side"] == -1 and f["bps_mid"] == pytest.approx(-row["bps_mid"])
    lg = M.momentum(two_days(day2_path(-1.0, 0.1)), "SPX500_USD", signal="first", mode="long").iloc[0]
    assert lg["side"] == 1


def test_penultimate_signal_uses_only_bars_before_entry():
    # flat 15:00-15:30, so penult has no direction and no trade; the last-window move is not used
    df = two_days(day2_path(open_move=1.0, late=0.5))
    assert len(M.momentum(df, "SPX500_USD", signal="penult")) == 0
    assert len(M.momentum(df, "SPX500_USD", signal="both")) == 0
    assert M.momentum(df, "SPX500_USD", signal="sum").iloc[0]["side"] == 1


def test_gap_fade_sells_an_up_gap():
    # pre-market (bars ending 09:05-09:35) at 101 = a +1% gap vs the 100 close,
    # then 12 bars of -0.05 to 100.4 at 10:35, flat after
    path = [101.0] * 7 + [101.0 - 0.05 * k for k in range(1, 13)]
    path += [path[-1]] * (84 - len(path))
    df = two_days(path)
    row = M.gap_fade(df, "SPX500_USD", delay=5, hold=60).iloc[0]
    assert row["side"] == -1
    # entry: open of the 09:35 bar = 101.0, exit: close of the bar ending 10:35 = 100.4
    assert row["bps_mid"] == pytest.approx(0.6 / 101.0 * 1e4)
    assert row["bps_net"] == pytest.approx((101.0 - 0.01 - 100.4 - 0.01) / 101.0 * 1e4)
    assert M.gap_fade(df, "SPX500_USD", delay=5, hold=60, mode="follow").iloc[0]["side"] == 1


def test_sessions_follow_local_time_across_dst():
    # 12 March 2024: New York already on summer time, 09:30 NY = 13:30 UTC
    d1 = bars("2024-03-11 13:00", [100.0] * 84)
    d2 = bars("2024-03-12 13:00", day2_path(1.0, 0.1))
    t = M.momentum(pd.concat([d1, d2]), "NAS100_USD", signal="first")
    assert len(t) == 1 and t.iloc[0]["side"] == 1
