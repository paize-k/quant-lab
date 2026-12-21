import numpy as np
import pandas as pd
import pytest

from quant_lab.forex import anomalies as A


def test_turn_of_month_holds_last_day_and_first_three():
    idx = pd.bdate_range("2024-01-02", "2024-02-29")
    w = A.turn_of_month_weight(idx, start=1, end=3)
    # earning days: 31 Jan (last), 1, 2, 5 Feb (first three); weight is set the close before
    held_on = w.shift(1).fillna(0)
    earned = list(held_on[held_on > 0].index.strftime("%m-%d"))
    assert {"01-31", "02-01", "02-02", "02-05"} <= set(earned)
    assert "01-30" not in earned and "02-06" not in earned


def test_hold_returns_pays_spread_and_financing():
    idx = pd.date_range("2024-03-04", periods=4, freq="B")
    close = pd.Series([100.0, 101.0, 102.0, 102.0], index=idx)
    half = pd.Series(0.0001, index=idx)
    w = pd.Series([1.0, 0.0, 0.0, 0.0], index=idx)            # long from close 0 to close 1
    fund = pd.Series(0.073, index=idx)
    r = A.hold_returns(close, half, w, fund)
    assert r.iloc[0] == pytest.approx(-0.0001)                 # entry half spread
    assert r.iloc[1] == pytest.approx(0.01 - 0.073 / 365 - 0.0001)
    assert r.iloc[2] == 0 and r.iloc[3] == 0


def test_ibs_entry_exit_and_max_days():
    idx = pd.bdate_range("2024-01-02", periods=6)
    bars = pd.DataFrame({"high": [10, 10, 10, 10, 10, 10], "low": [0] * 6,
                         "close": [5, 1, 3, 9, 1, 1]}, index=idx, dtype=float)
    w = A.mean_reversion_weight(bars, "ibs", entry=0.2, exit_=0.7, max_days=2)
    # day1 IBS .1 -> long; day2 .3 hold; day3 .9 exit; day4 .1 long; day5 hold (2nd day), then max
    assert list(w) == [0, 1, 1, 0, 1, 1]


def test_vol_managed_scales_down_in_high_vol():
    rng = np.random.default_rng(0)
    r = np.r_[rng.normal(0, 0.005, 100), rng.normal(0, 0.03, 100)]
    close = pd.Series(100 * np.exp(np.cumsum(r)), index=pd.bdate_range("2020-01-01", periods=200))
    w = A.vol_managed_weight(close, "var", target=0.15, cap=2.0, rebalance=1)
    assert w.iloc[90] == pytest.approx(2.0) and w.iloc[-1] < 0.2


def test_fx_carry_longs_high_rates():
    idx = pd.bdate_range("2024-01-01", periods=30, tz="UTC")
    close = pd.DataFrame({p: 1.0 for p, _ in A.G8_LEGS.values()}, index=idx)
    rates = pd.DataFrame({"USD": 5.0, "EUR": 4.0, "GBP": 5.25, "AUD": 4.35, "NZD": 5.5,
                          "JPY": -0.1, "CHF": 1.75, "CAD": 5.0}, index=idx)
    w = A.fx_carry_weights(close, rates, n=2, rebalance=1)
    last = w.iloc[-1]
    assert last["NZD_USD"] > 0 and last["GBP_USD"] > 0        # long NZD, GBP
    assert last["USD_JPY"] > 0 and last["USD_CHF"] > 0        # short JPY, CHF = long USD_JPY, USD_CHF
    assert last["EUR_USD"] == 0
