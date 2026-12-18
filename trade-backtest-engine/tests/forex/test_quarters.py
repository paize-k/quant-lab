import numpy as np
import pandas as pd
import pytest

from quant_lab.forex import quarters as Q


def bars(start_ny: str, closes, spread=0.0):
    """5-minute close-labelled UTC bars; open = previous close, +-1 wicks."""
    idx = pd.date_range(pd.Timestamp(start_ny, tz=Q.NY) + pd.Timedelta(minutes=5), periods=len(closes), freq="5min").tz_convert("UTC")
    c = np.asarray(closes, float)
    o = np.r_[c[0], c[:-1]]
    df = pd.DataFrame({"open": o, "high": np.maximum(o, c) + 1, "low": np.minimum(o, c) - 1, "close": c}, index=idx)
    for k in ("open", "high", "low", "close"):
        df[f"bid_{k}"], df[f"ask_{k}"] = df[k] - spread / 2, df[k] + spread / 2
    return df


def test_clock_mapping():
    df = bars("2024-03-05 17:55", [100] * 3)            # bars opening 17:55, 18:00, 18:05 New York (Tuesday)
    f = Q.frame(df)
    assert list(f["dq"]) == [3, 0, 0]
    assert f["day"].iloc[1] == f["day"].iloc[0] + 1     # 18:00 starts Wednesday's trading day
    assert list(f["wd"])[1] == 2                        # Wednesday
    df = bars("2024-03-06 05:55", [100] * 20)
    f = Q.frame(df)
    assert f["dq"].iloc[0] == 1 and f["dq"].iloc[1] == 2 and f["sq"].iloc[1] == 0
    assert f["sq"].iloc[19] == 1                       # 07:30 is the session's Q2


def test_signal_shorts_after_q2_sweeps_q1_high_only():
    cyc = pd.DataFrame({"hi1": [10, 10, 10, 10], "lo1": [5, 5, 5, 5], "hi2": [11, 9, 11, 9], "lo2": [6, 4, 4, 6],
                        "n1": 5, "n2": 5, "first3": 1})
    assert list(Q.signals(cyc)) == [-1, 1, 0, 0]


def _day(path):
    """A full trading day (18:00-18:00 NY) built from a per-quarter path of closes."""
    closes = []
    for seg in path:
        pts = seg if len(seg) > 2 else (seg[0], seg[1])
        n = 72 // (len(pts) - 1)
        for a, b in zip(pts, pts[1:]):
            closes += list(np.linspace(a, b, n))
    return bars("2024-03-05 18:00", closes)


def test_day_level_short_hits_its_stop_or_exits_at_q3_end():
    # Q1 100..100 (range 99-101), Q2 rises to 105 then back (sweeps the high only), Q3 falls to 90
    df = _day([(100, 100), (100, 105, 102), (102, 90), (90, 90)])
    st = Q.setups(df, "day", "none", "q3")
    assert len(st) == 1 and st["side"].iloc[0] == -1
    assert st["stop"].iloc[0] == pytest.approx(106)    # Q2's high (+1 wick)
    r = Q.simulate(df, st)
    assert r["r_mid"].iloc[0] > 0
    df2 = _day([(100, 100), (100, 105, 102), (102, 110), (110, 110)])
    r2 = Q.simulate(df2, Q.setups(df2, "day", "none", "q3"))
    assert r2["r_mid"].iloc[0] == pytest.approx(-1.0)


def test_spread_costs_and_flip():
    df = _day([(100, 100), (100, 105, 102), (102, 90), (90, 90)])
    st = Q.setups(df, "day", "none", "q3")
    mid = Q.simulate(df, st)["r_mid"].iloc[0]
    for k in ("open", "high", "low", "close"):
        df[f"bid_{k}"], df[f"ask_{k}"] = df[k] - 0.5, df[k] + 0.5
    r = Q.simulate(df, st)
    assert r["r_net"].iloc[0] < mid
    rf = Q.simulate(df, st, flip=np.array([-1]))
    assert rf["side"].iloc[0] == 1 and rf["r_mid"].iloc[0] < 0


def test_target_and_alignment_filter():
    df = _day([(100, 100), (100, 105, 102), (102, 90), (90, 90)])
    st = Q.setups(df, "day", "none", "q4")
    r = Q.simulate(df, st, rr=1.0)
    assert r["r_mid"].iloc[0] == pytest.approx(1.0)
    assert len(Q.setups(df, "day", "q3", "q3")) == 1         # it's a Wednesday
    assert len(Q.setups(df, "day", "q3dir", "q3")) == 0      # no Monday/Tuesday data: no weekly direction
