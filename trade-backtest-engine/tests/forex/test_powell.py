import numpy as np
import pandas as pd
import pytest

from quant_lab.forex import powell as P


def bars(start_ny: str, closes, spread=0.0):
    """5-minute close-labelled UTC bars; open = previous close, +-1 wicks."""
    idx = pd.date_range(pd.Timestamp(start_ny, tz=P.NY) + pd.Timedelta(minutes=5), periods=len(closes),
                        freq="5min").tz_convert("UTC")
    c = np.asarray(closes, float)
    o = np.r_[c[0], c[:-1]]
    df = pd.DataFrame({"open": o, "high": np.maximum(o, c) + 1, "low": np.minimum(o, c) - 1, "close": c}, index=idx)
    for k in ("open", "high", "low", "close"):
        df[f"bid_{k}"], df[f"ask_{k}"] = df[k] - spread / 2, df[k] + spread / 2
    return df


def at(hhmm: str) -> int:
    """Bar number within a trading day (18:00 start) of the bar opening at hh:mm NY."""
    h, m = map(int, hhmm.split(":"))
    return ((h * 60 + m - 18 * 60) % 1440) // 5


def two_days(ny_path, after=97.0):
    day1 = [99.0] * 288                                 # PDH 100, PDL 98
    day2 = [100.0] * 288                                # Asia 99-101
    day2[at("03:00")] = 102.0                           # London takes PDH and Asia high (wick 103) ...
    day2[at("03:05")] = 100.0                           # ... and closes back below
    start = at("08:40")
    for k, v in enumerate(ny_path):
        day2[start + k] = v
    for k in range(start + len(ny_path), at("16:00")):
        day2[k] = after
    return bars("2024-03-04 18:00", day1 + day2)


def test_clock_minutes():
    df = bars("2024-03-04 17:55", [100] * 3)
    f = P.clock(df)
    assert list(f["min"]) == [17 * 60 + 55, 18 * 60, 18 * 60 + 5]
    assert f["day"].iloc[1] == f["day"].iloc[0] + 1


def test_london_sweep_gives_short_bias_and_cisd_entry():
    df = two_days([101.0, 102.0, 99.5])                  # NY sweeps its high (103), then closes below the run's open
    st = P.setups(df, stop="swing")
    assert len(st) == 1
    row = st.iloc[0]
    assert row["side"] == -1
    assert row["entry"] == 288 + at("08:50") + 1        # next bar after the CISD close
    assert row["stop"] == pytest.approx(103.0)
    assert row["target"] == pytest.approx(98.0)          # untaken PDL is the draw
    tr = P.simulate(df, st, exit="dol")
    assert tr["r_mid"].iloc[0] == pytest.approx((99.5 - 98.0) / (103.0 - 99.5))


def test_no_bias_when_london_does_not_sweep():
    df = two_days([101.0, 102.0, 99.5])
    df.iloc[288 + at("03:00"), df.columns.get_loc("close")] = 100.0
    for k in ("high", "bid_high", "ask_high"):
        df.iloc[288 + at("03:00"), df.columns.get_loc(k)] = 101.0
        df.iloc[288 + at("03:05"), df.columns.get_loc(k)] = 101.0
    assert len(P.setups(df, bias="london")) == 0
    assert len(P.setups(df, bias="none")) == 1            # the CISD itself is still there


def test_premium_filter_and_fixed_stop():
    df = two_days([101.0, 102.0, 99.5])
    assert len(P.setups(df, pda=True)) == 1              # sweep high 103 is above the midnight open (100)
    st = P.setups(df, stop=0.001)
    assert st["stop"].iloc[0] == pytest.approx(99.5 * 1.001)


def test_trailing_stop_moves_to_new_swing_highs_only_tighter():
    # short from 100 with stop 105; a lower swing high (101.5) forms, then price rallies through it
    h = np.array([100.5, 99.5, 101.5, 99.0, 99.0, 102.0])
    l = h - 1.0
    o = np.array([100, 99, 100.5, 98.5, 98.5, 100])
    c = np.array([99, 99, 99, 98.5, 98.5, 101.8])
    px = P._path(o, h, l, c, 0, 5, -1, 105.0, None, True, h, l)
    assert px == pytest.approx(101.5)                    # trailed to the swing high at bar 2
    px = P._path(o, h, l, c, 0, 5, -1, 105.0, None, False, h, l)
    assert px == pytest.approx(101.8)                    # untrailed: flat at the last close


def test_costs_cut_r_and_bad_args():
    df = two_days([101.0, 102.0, 99.5])
    st = P.setups(df)
    wide = P.simulate(bars("2024-03-04 18:00", list(df["close"]), spread=0.5), st, exit="dol")
    assert wide["r_net"].iloc[0] < wide["r_mid"].iloc[0]
    with pytest.raises(ValueError):
        P.setups(df, bias="maybe")
    with pytest.raises(ValueError):
        P.setups(df, bias="random_time")
    with pytest.raises(ValueError):
        P.simulate(df, st, exit="moon")
