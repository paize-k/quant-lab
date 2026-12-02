"""Portfolio momentum strategies across the major pairs (vectorised, daily).

These hold a position in every pair (or every currency) all the time and
rebalance on a schedule, so they are tested as a portfolio of daily returns
rather than trade by trade.

* ``tsmom``: time-series momentum. Each pair is long if its return over the
  last ``lookback`` days is positive, short if negative, sized so each pair
  contributes the same volatility. The textbook trend-following portfolio
  (Moskowitz, Ooi & Pedersen, 2012).
* ``xsmom``: cross-sectional momentum on *currencies*. Each currency's
  strength is its return against USD over ``lookback`` days (USD itself = 0).
  Buy the ``n`` strongest and sell the ``n`` weakest, every rebalance. Asks
  "which currencies are winning relative to the others", not "is this pair
  going up".

Costs: every change in position pays half the pair's median bid/ask spread
(as a fraction of price) on the amount traded. Overnight swap/carry is *not*
included because historical rates are not available here; for tsmom and
xsmom that can move results by roughly +/-1-3% a year.
"""

from __future__ import annotations

from typing import Dict, Mapping

import numpy as np
import pandas as pd

TRADING_DAYS = 260
# currency -> (pair that trades it against USD, +1 if the currency is the base)
USD_LEGS = {"EUR": ("EUR_USD", 1), "GBP": ("GBP_USD", 1), "AUD": ("AUD_USD", 1),
            "JPY": ("USD_JPY", -1), "CHF": ("USD_CHF", -1), "CAD": ("USD_CAD", -1)}


def daily_panel(frames: Mapping[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Daily (00:00 UTC) mid closes and half-spread-as-fraction-of-price per pair."""
    close, cost = {}, {}
    for sym, df in frames.items():
        c = df["close"].resample("1D", label="right", closed="right").last()
        sp = ((df["ask_close"] - df["bid_close"]) / df["close"]).resample("1D", label="right", closed="right").median()
        keep = c.notna() & (c.index.dayofweek < 6)
        close[sym], cost[sym] = c[keep], (sp[keep] / 2)
    close = pd.DataFrame(close).dropna(how="all").ffill()
    cost = pd.DataFrame(cost).reindex(close.index).ffill()
    return {"close": close, "half_spread": cost}


def _vol(rets: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    return rets.rolling(window, min_periods=window // 2).std() * np.sqrt(TRADING_DAYS)


def _run(weights: pd.DataFrame, rets: pd.DataFrame, half_spread: pd.DataFrame, rebalance: int):
    """Hold ``weights`` (set at day t's close, rebalanced every ``rebalance``
    days) over day t+1. Returns (daily net return, daily cost, turnover)."""
    w = weights.copy()
    keep = np.zeros(len(w), dtype=bool)
    keep[::rebalance] = True
    w[~keep] = np.nan
    w = w.ffill().fillna(0.0)
    turnover = w.diff().abs().fillna(w.abs())
    cost = (turnover * half_spread.reindex(w.index).fillna(0)).sum(axis=1)
    gross = (w.shift(1) * rets).sum(axis=1)
    return gross - cost, cost, turnover.sum(axis=1)


def tsmom(panel, lookback: int = 126, rebalance: int = 5, target_vol: float = 0.10):
    close = panel["close"]
    rets = close.pct_change()
    sig = np.sign(close.pct_change(lookback))
    n = close.shape[1]
    w = sig * (target_vol / np.sqrt(n)) / _vol(rets)
    return _run(w.clip(-3, 3), rets, panel["half_spread"], rebalance)


def xsmom(panel, lookback: int = 63, rebalance: int = 5, n: int = 2, target_vol: float = 0.10):
    close = panel["close"]
    legs = {c: close[p] ** s for c, (p, s) in USD_LEGS.items() if p in close}
    strength = pd.DataFrame(legs).pct_change(lookback)
    strength["USD"] = 0.0
    ranks = strength.rank(axis=1, ascending=False)
    k = strength.notna().sum(axis=1)
    cur_w = (ranks.le(n).astype(float) - ranks.gt(k.values[:, None] - n).astype(float))
    cur_w = cur_w.where(strength.notna(), 0.0)
    # trade each non-USD currency through its USD pair
    pair_w = pd.DataFrame({p: cur_w[c] * s for c, (p, s) in USD_LEGS.items() if p in close}, index=close.index)
    rets = close[pair_w.columns].pct_change()
    pair_w = pair_w * (target_vol / np.sqrt(2 * n)) / _vol(rets)
    return _run(pair_w.clip(-3, 3), rets, panel["half_spread"][pair_w.columns], rebalance)
