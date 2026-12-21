import numpy as np
import pandas as pd
import pytest

from quant_lab.forex import multi_trend as T

ZERO = {"index": 0.0, "commodity": 0.0, "bond": 0.0, "fx": 0.0}


def daily(sym_closes: dict, half_spread=0.0):
    idx = pd.bdate_range("2020-01-06", periods=len(next(iter(sym_closes.values()))), tz="UTC") + pd.Timedelta(days=1)
    frames = {}
    for s, c in sym_closes.items():
        c = np.asarray(c, float)
        df = pd.DataFrame({"open": c, "high": c, "low": c, "close": c}, index=idx)
        for k in ("open", "high", "low", "close"):
            df[f"bid_{k}"], df[f"ask_{k}"] = df[k] * (1 - half_spread), df[k] * (1 + half_spread)
        frames[s] = df
    return frames


def wiggle(n, drift, seed):
    r = np.random.default_rng(seed).normal(drift, 0.01, n)
    return 100 * np.exp(np.cumsum(r))


def test_uptrend_is_held_long_and_downtrend_short():
    p = T.panel(daily({"XAU_USD": wiggle(400, 0.006, 1), "XAG_USD": wiggle(400, -0.006, 2)}))
    net, cost, w = T.book(p, lookback=63, rebalance=5, markup=ZERO)
    assert (w["XAU_USD"].iloc[100:] > 0).all() and (w["XAG_USD"].iloc[100:] < 0).all()
    assert net.iloc[100:].mean() > 0
    _, _, wf = T.book(p, lookback=63, rebalance=5, mode="fade", markup=ZERO)
    assert (wf["XAU_USD"].iloc[100:] < 0).all()


def test_weights_only_change_on_rebalance_days_and_size_by_vol():
    p = T.panel(daily({"SPX500_USD": wiggle(300, 0.002, 3), "USB10Y_USD": 100 + np.cumsum(np.full(300, 0.05))
                       + np.random.default_rng(4).normal(0, 0.02, 300)}))
    _, _, w = T.book(p, lookback=21, rebalance=21, markup=ZERO)
    changes = np.flatnonzero(w.diff().abs().sum(axis=1).to_numpy()[1:] > 0) + 1
    assert all(k % 21 == 0 for k in changes)
    # the calmer bond gets the bigger notional
    assert w["USB10Y_USD"].iloc[-1] > w["SPX500_USD"].iloc[-1] > 0


def test_funding_dividends_and_carry_signs():
    idx = pd.bdate_range("2024-01-02", periods=5, tz="UTC")
    rates = pd.DataFrame({"USD": 5.0, "JPY": 0.0, "EUR": 4.0}, index=idx)
    cf = T.carry_and_funding(idx, ["SPX500_USD", "USD_JPY", "DE30_EUR"], rates)
    day = cf.iloc[1]                        # one calendar day
    assert day["SPX500_USD"] == pytest.approx((-5.0 + 1.8) / 100 / 365)
    assert day["USD_JPY"] == pytest.approx(5.0 / 100 / 365)
    assert day["DE30_EUR"] == pytest.approx(-4.0 / 100 / 365)
