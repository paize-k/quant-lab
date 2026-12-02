import numpy as np
import pandas as pd

from quant_lab.forex.gold_filter import GOLD, buy_and_hold, sharpe_diff_bootstrap, signal, trend_filter


def _panel(prices):
    idx = pd.date_range("2020-01-07", periods=len(prices), freq="B", tz="UTC")
    close = pd.DataFrame({GOLD: prices}, index=idx)
    return {"close": close, "half_spread": pd.DataFrame({GOLD: 0.0}, index=idx)}


def test_sma_filter_is_flat_in_a_downtrend_and_long_in_an_uptrend():
    up = np.linspace(100, 200, 300)
    s = signal(pd.Series(up), "sma", 50)
    assert s.iloc[:50].isna().all() and (s.iloc[60:] == 1).all()
    s = signal(pd.Series(up[::-1]), "mom", 50)
    assert (s.iloc[60:] == 0).all()


def test_flat_filter_pays_no_financing_while_buy_and_hold_does():
    p = _panel(np.linspace(200, 100, 400))  # steady fall
    f_net, _, _ = trend_filter(p, "sma", 50)
    b_net, _, _ = buy_and_hold(p)
    assert f_net.iloc[100:].abs().max() == 0       # out of gold, no P&L, no financing
    assert b_net.sum() < -0.4                      # held the whole fall


def test_signal_uses_only_the_past():
    # today's position is decided at today's close and only earns tomorrow's return
    prices = np.r_[np.full(60, 100.0), 150.0, np.full(20, 150.0)]
    net, _, _ = trend_filter(_panel(prices), "mom", 5, markup=0.0)
    jump_day = 60
    assert net.iloc[jump_day] <= 0                 # was flat (no momentum) when the jump happened


def test_bootstrap_never_prefers_an_identical_series_and_high_for_a_clear_winner():
    rng = np.random.default_rng(1)
    a = pd.Series(rng.normal(0, 0.01, 1500))
    assert sharpe_diff_bootstrap(a, a, draws=200) == 0
    assert sharpe_diff_bootstrap(a + 0.002, a, draws=200) > 0.95
