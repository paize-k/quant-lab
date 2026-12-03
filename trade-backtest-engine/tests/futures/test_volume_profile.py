"""Volume profile, TPO, SMT and the ledge simulator on hand-made data."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from quant_lab.futures.volume_profile import (
    LedgeParams, build_profile, build_tpo, find_lvns, ismt, prepare_days, run_ledge,
    session_dates, single_print_zones, smt,
)
from quant_lab.futures.volume_profile.ledge import Costs, DayContext, daily_r, day_bias, day_levels

COSTS = Costs(tick_size=0.25, tick_value=1.25, fees_round_turn=1.90)


# ---- profile ---------------------------------------------------------------

def test_profile_spreads_volume_evenly_and_keeps_the_total():
    p = build_profile(np.array([103.0, 100.8]), np.array([100.0, 100.2]),
                      np.array([300.0, 50.0]), bin_size=1.0, smooth_sigma=0)
    # bar 1 covers bins 100, 101, 102 -> 100 each; bar 2 sits inside bin 100
    assert p.volume.sum() == pytest.approx(350.0)
    assert list(p.volume) == pytest.approx([150.0, 100.0, 100.0])
    assert p.poc == pytest.approx(100.5)


def two_shelves(gap_volume=5.0):
    v = np.r_[np.full(20, 100.0), np.full(5, gap_volume), np.full(20, 80.0)]
    lo = 1000 + np.arange(v.size)
    return build_profile(lo + 1.0, lo.astype(float), v, bin_size=1.0, smooth_sigma=1.0)


def test_lvn_found_in_the_valley_between_two_shelves():
    lv = find_lvns(two_shelves())
    assert len(lv) == 1
    assert 1020 <= lv[0] <= 1025


def test_no_lvn_when_the_valley_is_shallow():
    assert find_lvns(two_shelves(gap_volume=90.0), depth=0.7) == []


def test_value_area_holds_70_percent_and_contains_poc():
    p = two_shelves()
    val, vah = p.value_area()
    inside = p.volume[(p.prices > val) & (p.prices < vah)].sum()
    assert inside >= 0.7 * p.volume.sum()
    assert val <= p.poc <= vah


def test_session_starts_at_6pm_new_york():
    ts = pd.DatetimeIndex(["2026-03-02 17:59", "2026-03-02 18:00", "2026-03-03 16:59"],
                          tz="America/New_York").tz_convert("UTC")
    d = session_dates(ts)
    assert str(d[0]) == "2026-03-02" and str(d[1]) == "2026-03-03" and str(d[2]) == "2026-03-03"


# ---- TPO -------------------------------------------------------------------

def tpo_frame(ranges):
    """One 30-minute period per (low, high)."""
    idx = pd.date_range("2026-03-02 14:30", periods=len(ranges), freq="30min", tz="UTC")
    return pd.DataFrame({"low": [a for a, _ in ranges], "high": [b for _, b in ranges]}, index=idx)


def test_single_prints_inside_profile_but_not_tails():
    # A: 100-104, B: 104-112 (fast move up), C,D: 108-112. Bins 104-107 are single prints,
    # bins 100-103 are only A as well but reach the low -> tail.
    t = build_tpo(tpo_frame([(100, 104), (104, 112), (108, 112), (108, 112)]), bin_size=1.0)
    zones = single_print_zones(t, min_bins=2)
    assert zones == []  # 100-107 is one run touching the low: a tail
    t2 = build_tpo(tpo_frame([(100, 104), (100, 104), (104, 112), (108, 112), (108, 112)]), 1.0)
    assert single_print_zones(t2, min_bins=2) == [(104.0, 108.0)]


def test_upper_share_reads_acceptance():
    t = build_tpo(tpo_frame([(100, 110), (106, 110), (106, 110), (107, 110)]), 1.0)
    assert t.upper_share() > 0.6


# ---- SMT -------------------------------------------------------------------

def test_ismt_bullish_when_only_one_market_makes_a_lower_low():
    la, lb = np.array([10.0, 9.0]), np.array([20.0, 20.5])
    ha, hb = np.array([11.0, 10.5]), np.array([21.0, 21.0])
    assert ismt(la, ha, lb, hb, 1) == 1
    assert ismt(la, ha, la - 0.0, ha, 1) == 0  # both agree -> nothing


def test_smt_bearish_when_only_one_market_makes_a_higher_high():
    n = 20
    ha = np.r_[np.full(17, 10.0), [10.5, 10.2, 10.1]]
    hb = np.full(n, 20.0)
    la, lb = np.full(n, 9.0), np.full(n, 19.0)
    assert smt(la, ha, lb, hb, n - 1, lookback=15, recent=3) == -1


# ---- simulator ---------------------------------------------------------------

def day_ctx(lows, highs, closes, level=100.0, upper=0.7, sp=(), pocs=(150.0,)):
    n = len(closes)
    minutes = 9 * 60 + np.arange(n)  # bar 0 = 09:00, bar 30 = 09:30
    ts = pd.date_range("2026-03-02 14:00", periods=n, freq="1min", tz="UTC")
    c = np.asarray(closes, float)
    return DayContext(day=ts[0].date(), minutes=minutes, o=np.r_[c[0], c[:-1]], h=np.asarray(highs, float),
                      l=np.asarray(lows, float), c=c, hb=np.asarray(highs, float) + 50,
                      lb=np.asarray(lows, float) + 50, i0=30, price_0930=float(c[29]),
                      lvns={0: [level], 1: [level], 2: []}, pre_counts={0: np.zeros(1, int), 1: np.zeros(1, int),
                                                                     2: np.zeros(0, int)},
                      pocs=list(pocs), tpo_upper={"prior_rth": upper, "overnight": upper},
                      sp_zones=list(sp), bin_size=1.0, ts=ts)


def path(touch_low, after):
    """30 flat bars at 104, a dip to ``touch_low`` at 09:30, then ``after`` closes."""
    closes = [104.0] * 30 + [101.0] + list(after)
    lows = [103.5] * 30 + [touch_low] + [x - 0.25 for x in after]
    highs = [104.5] * 30 + [104.0] + [x + 0.25 for x in after]
    return lows, highs, closes


P = LedgeParams(smt_mode="off", stop_bps=100.0, target_r=1.0, use_sp_target=False, align=True,
                avoid_poc=False, sp_mode="ignore")


def test_long_limit_at_level_hits_target():
    ctx = day_ctx(*path(99.5, [101, 102, 104, 106, 107]))
    tr = run_ledge([ctx], P, COSTS)
    assert len(tr) == 1
    t = tr[0]
    assert t.side == 1 and t.entry == 100.0 and t.reason == "target"
    assert t.stop == pytest.approx(99.0)        # 100 bps of ~104 = 1.04, rounded to the tick
    assert t.target == pytest.approx(101.0)     # 1R
    assert t.pnl_usd == pytest.approx(1.0 * 5 - 1.90)


def test_no_fill_without_trade_through():
    ctx = day_ctx(*path(100.0, [101, 102, 104]))   # touched exactly, never through
    assert run_ledge([ctx], P, COSTS) == []


def test_same_bar_stop_is_assumed_first():
    ctx = day_ctx(*path(98.75, [101, 104]))         # fill and stop in the touch bar
    tr = run_ledge([ctx], P, COSTS)
    assert tr[0].reason == "stop"
    assert tr[0].exit == pytest.approx(98.75)       # stop 99.0 minus 1 tick slippage


def test_bias_and_filters():
    ctx = day_ctx(*path(99.5, [101, 102]), upper=0.5)
    assert day_bias(ctx, P) == 0 and run_ledge([ctx], P, COSTS) == []
    # POC just above the level blocks the long
    ctx = day_ctx(*path(99.5, [101, 102, 104]), pocs=(100.3,))
    assert run_ledge([ctx], dataclasses.replace(P, avoid_poc=True), COSTS) == []
    # alignment: a level seen in only one profile is dropped
    ctx = day_ctx(*path(99.5, [101]))
    ctx.lvns[1] = [130.0]
    assert len(day_levels(ctx, P)[0]) == 0
    assert len(day_levels(ctx, dataclasses.replace(P, align=False))[0]) == 2


def test_single_print_is_the_target():
    ctx = day_ctx(*path(99.5, [101, 102, 103, 104]), sp=[(103.0, 105.0)])
    tr = run_ledge([ctx], dataclasses.replace(P, use_sp_target=True, target_r=10), COSTS)
    assert tr[0].target == 103.0 and tr[0].reason == "target"


def test_daily_r_has_zero_days():
    ctx = day_ctx(*path(99.5, [101, 102, 104, 106]))
    s = daily_r(run_ledge([ctx], P, COSTS), [ctx])
    assert len(s) == 1 and s.iloc[0] > 0


# ---- no look-ahead -----------------------------------------------------------

def synthetic(seed=1, days=8):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-03-01 23:00", periods=days * 24 * 60, freq="1min", tz="UTC")
    ny = idx.tz_convert("America/New_York")
    idx = idx[~((ny.hour == 17))]  # daily halt
    px = 5000 + np.cumsum(rng.normal(0, 0.5, idx.size))
    df = pd.DataFrame({"open": px, "close": px + rng.normal(0, 0.2, idx.size)}, index=idx)
    df["high"] = df[["open", "close"]].max(axis=1) + 0.5
    df["low"] = df[["open", "close"]].min(axis=1) - 0.5
    df["volume"] = rng.integers(10, 1000, idx.size).astype(float)
    return df


def test_levels_and_bias_ignore_the_future():
    a, b = synthetic(1), synthetic(2)
    base = prepare_days(a, b, 1.0, max_lookback=2)
    assert base, "synthetic data should give some sessions"
    d = base[-1]
    cut = pd.Timestamp(f"{d.day} 09:31", tz="America/New_York").tz_convert("UTC")
    a2 = a.copy()
    later = a2.index >= cut
    a2.loc[later, ["open", "high", "low", "close"]] += 300.0
    a2.loc[later, "volume"] *= 50
    d2 = prepare_days(a2, b, 1.0, max_lookback=2)[-1]
    assert d2.lvns == d.lvns and d2.pocs == d.pocs and d2.tpo_upper == d.tpo_upper
    assert d2.sp_zones == d.sp_zones and d2.price_0930 == d.price_0930
