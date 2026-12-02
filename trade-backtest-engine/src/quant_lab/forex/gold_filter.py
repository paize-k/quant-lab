"""Long-only trend filter on gold, compared with simply holding it.

The question is not "can trend following on gold make money" (it does, but
less than holding gold did) but "does stepping aside when gold is in a
downtrend improve on holding it?" A trend filter usually gives up some
return in exchange for smaller drawdowns, so the comparison is made on
risk-adjusted terms (Sharpe, and drawdown at equal volatility).

Rules (signal at day t's 00:00 UTC close, held over day t+1):

* ``sma``: hold gold while its close is above the ``n``-day simple average.
* ``mom``: hold gold while its return over the last ``n`` days is positive.

Exposure: ``target_vol`` None holds one unit of notional per unit of
equity (same as buy-and-hold). A number sizes the position to that annual
volatility using the last 60 days (capped at 2x), and buy-and-hold is then
sized the same way so the two stay comparable.

Returns are *excess* returns: a long gold CFD pays the USD interest rate
plus the broker's markup on the notional, so both the filter and
buy-and-hold are charged USD policy rate (BIS, lagged one month) plus
``markup`` per year on what they hold. Cash earns the risk-free rate, which
is the zero of an excess return. Every change of position pays half the
day's median bid/ask spread.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from quant_lab.forex.momentum import TRADING_DAYS, _vol, daily_rates

GOLD = "XAU_USD"


def _exposure(close: pd.Series, target_vol: Optional[float]) -> pd.Series:
    if target_vol is None:
        return pd.Series(1.0, index=close.index)
    return (target_vol / _vol(close.pct_change().to_frame())[close.name]).clip(upper=2.0)


def _hold(weight: pd.Series, panel, markup: float):
    """Hold ``weight`` (decided at t's close) over day t+1; net excess return,
    cost and turnover per day."""
    close, half = panel["close"][GOLD], panel["half_spread"][GOLD]
    w = weight.fillna(0.0)
    turnover = w.diff().abs().fillna(w.abs())
    days = pd.Series(w.index, index=w.index).diff().dt.days.fillna(1)
    usd = daily_rates(w.index)["USD"].fillna(0.0) / 100
    held = w.shift(1).fillna(0.0)
    financing = held * (usd + markup) / 365 * days
    spread = turnover * half.reindex(w.index).fillna(0.0)
    net = held * close.pct_change().fillna(0.0) - financing - spread
    return net, spread + held * markup / 365 * days, turnover


def signal(close: pd.Series, rule: str, n: int) -> pd.Series:
    if rule == "sma":
        on = close > close.rolling(n).mean()
    elif rule == "mom":
        on = close.pct_change(n) > 0
    else:
        raise ValueError(f"unknown rule {rule!r}")
    return on.astype(float).where(close.shift(n).notna())


def trend_filter(panel, rule: str = "sma", n: int = 200, target_vol: Optional[float] = None,
                 markup: float = 0.01):
    close = panel["close"][GOLD]
    return _hold(signal(close, rule, n) * _exposure(close, target_vol), panel, markup)


def buy_and_hold(panel, target_vol: Optional[float] = None, markup: float = 0.01):
    close = panel["close"][GOLD]
    return _hold(_exposure(close, target_vol), panel, markup)


def time_in_market(panel, rule: str, n: int) -> float:
    s = signal(panel["close"][GOLD], rule, n).dropna()
    return float(s.mean()) if len(s) else float("nan")


def sharpe_diff_bootstrap(a: pd.Series, b: pd.Series, block: int = 21, draws: int = 2000,
                          seed: int = 0) -> float:
    """Share of moving-block bootstrap resamples in which ``a`` has the higher
    annualised Sharpe than ``b`` (same days drawn for both, so their
    correlation is kept). 0.5 means no evidence either way."""
    x = pd.concat([a, b], axis=1).dropna().values
    n = len(x)
    if n < 2 * block:
        return float("nan")
    rng = np.random.default_rng(seed)
    starts = np.arange(n - block + 1)
    k = int(np.ceil(n / block))
    wins = 0
    for _ in range(draws):
        idx = (rng.choice(starts, k)[:, None] + np.arange(block)).ravel()[:n]
        s = x[idx]
        sd = s.std(axis=0, ddof=1)
        sr = np.where(sd > 0, s.mean(axis=0) / sd, 0.0) * np.sqrt(TRADING_DAYS)
        wins += sr[0] > sr[1]
    return wins / draws
