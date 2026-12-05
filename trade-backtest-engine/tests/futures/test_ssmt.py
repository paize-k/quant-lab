import numpy as np
import pandas as pd
import pytest

from quant_lab.futures.ssmt import (
    build_trades, make_pair, pick, quarters, random_times, simulate, sweep_events, wall_minutes,
)

# 2024-01-10 09:00 New York = 14:00 UTC (winter)
T0 = pd.Timestamp("2024-01-10 14:00", tz="UTC")


def frame(lows, highs=None, closes=None, start=T0):
    n = len(lows)
    lows = np.asarray(lows, float)
    highs = np.asarray(highs if highs is not None else lows + 1.0, float)
    closes = np.asarray(closes if closes is not None else (lows + highs) / 2, float)
    opens = np.r_[closes[0], closes[:-1]]
    idx = pd.date_range(start, periods=n, freq="1min")
    return pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes}, index=idx)


def pair_of(a, b):
    p = make_pair(a, b, ["NQ", "ES"], [0.0, 0.0])
    p.atr[:] = 10.0
    return p


def test_quarter_boundaries_new_york():
    idx = pd.DatetimeIndex([T0 - pd.Timedelta(hours=3), T0, T0 + pd.Timedelta(minutes=22),
                            T0 + pd.Timedelta(minutes=23)])
    w = wall_minutes(idx)
    assert list(quarters(w, "day").q) == [2, 2, 2, 2]          # NY AM 06:00-12:00
    assert list(quarters(w, "session").q) == [0, 2, 2, 2]      # 06:00 is Q1; 09:00-10:30 is Q3
    assert list(quarters(w, "90m").q) == [0, 0, 0, 1]          # 22.5-minute quarters
    # summer time: 09:00 New York = 13:00 UTC
    s = wall_minutes(pd.DatetimeIndex([pd.Timestamp("2024-07-10 13:00", tz="UTC")]))
    assert quarters(s, "90m").q[0] == 0 and quarters(s, "session").q[0] == 2


def _sweep_case(b_low_at_30=99.8):
    # 45 bars = two 90m-cycle quarters (09:00-09:22, 09:23-09:44)
    la = np.full(45, 99.5)
    lb = np.full(45, 99.5)
    la[30] = 99.0                       # NQ takes out the 99.5 low at 09:30
    lb[23:] = 99.7
    lb[30] = b_low_at_30
    return frame(la), frame(lb, highs=np.full(45, 100.5))


def test_smt_divergence_found_on_the_sweep_bar():
    a, b = _sweep_case()
    p = pair_of(a, b)
    ev = sweep_events(p, "90m")
    t = pick(ev, "smt")
    assert len(t) == 1
    row = t.iloc[0]
    assert (row.k, row.d, row.sig, row.q) == (0, 1, 30, 1)


def test_both_markets_sweeping_is_not_smt():
    a, b = _sweep_case(b_low_at_30=99.0)
    ev = sweep_events(pair_of(a, b), "90m")
    assert pick(ev, "smt").empty
    assert len(pick(ev, "nosmt")) == 1


def test_confirm_waits_for_close_back_inside():
    a, b = _sweep_case()
    closes = a["close"].to_numpy().copy()
    closes[30:33] = 99.2               # still below 99.5 until bar 33
    a["close"] = closes
    a["high"] = np.maximum(a["high"], closes)
    ev = sweep_events(pair_of(a, b), "90m", entry="confirm")
    assert pick(ev, "smt").iloc[0].sig == 33


def test_lag_two_needs_quarter_two():
    a, b = _sweep_case()
    ev = sweep_events(pair_of(a, b), "90m", lag=2)
    assert ev.table.empty


def test_trade_levels_swept_and_held():
    a, b = _sweep_case()
    p = pair_of(a, b)
    ev = sweep_events(p, "90m")
    t = build_trades(p, ev, pick(ev, "smt"), trade="swept", target="rr2")
    assert t.k[0] == 0 and t.e[0] == 31
    assert t.stop[0] == pytest.approx(99.0 - 1.0)            # sweep low - 0.1 x ATR 10
    assert t.target[0] == pytest.approx(t.entry[0] + 2 * (t.entry[0] - t.stop[0]))
    h = build_trades(p, ev, pick(ev, "smt"), trade="held", target="range", min_reward=0.1)
    assert h.k[0] == 1
    assert h.stop[0] == pytest.approx(99.5 - 1.0)            # the low ES held - buffer
    assert h.target[0] == pytest.approx(100.5)               # top of the previous quarter
    # one 22.5-minute quarter of holding, at most
    assert p.wall[t.cap[0]] - p.wall[t.e[0]] <= 22


def test_simulate_stop_first_and_target():
    a, b = _sweep_case()
    p = pair_of(a, b)
    ev = sweep_events(p, "90m")
    t = build_trades(p, ev, pick(ev, "smt"))
    # nothing moves afterwards: time exit at the close, a small R
    r0 = simulate(p, t)[0]
    assert abs(r0) < 0.5
    # a bar that spans both the stop and the target counts as a loss
    p.m[0].l[35], p.m[0].h[35] = t.stop[0] - 1, t.target[0] + 1
    assert simulate(p, t)[0] == pytest.approx(-1.0)
    # target first
    p.m[0].l[35] = 99.5
    assert simulate(p, t)[0] == pytest.approx(2.0)


def test_random_times_keep_distances():
    a, b = _sweep_case()
    p = pair_of(a, b)
    ev = sweep_events(p, "90m")
    t = build_trades(p, ev, pick(ev, "smt"))
    r = random_times(p, ev, t, np.random.default_rng(0))
    assert len(r) == 1
    assert r.risk[0] == pytest.approx(t.risk[0])
    assert 23 <= r.e[0] - 1 <= 44


def test_range_target_too_close_is_skipped():
    a, b = _sweep_case()
    p = pair_of(a, b)
    ev = sweep_events(p, "90m")
    # ES enters at 100.15 with the stop at 98.5: 0.35 points to 100.5 is under 0.5 R
    assert len(build_trades(p, ev, pick(ev, "smt"), trade="held", target="range")) == 0
