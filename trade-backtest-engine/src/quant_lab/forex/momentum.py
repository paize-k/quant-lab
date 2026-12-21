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

* ``carry_trade``: buy the currencies with the highest central-bank rates
  and sell the lowest, collecting the interest difference every night. The
  oldest documented FX premium, and the one that crashes hardest in panics.

Costs: every change in position pays half the pair's median bid/ask spread
(as a fraction of price) on the amount traded. Carry: every position earns
(or pays) the base minus quote central-bank rate each calendar day, using
BIS policy rates lagged one month (no look-ahead), minus a broker financing
markup of ``markup`` per year on the notional held. Real broker financing
also tracks short-term money-market rates rather than policy rates exactly,
so treat carry figures as approximate.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Optional

import numpy as np
import pandas as pd

RATES_CSV = Path(__file__).resolve().parent / "data" / "policy_rates_bis.csv"
AREA_CCY = {"US": "USD", "XM": "EUR", "GB": "GBP", "JP": "JPY", "CH": "CHF", "CA": "CAD", "AU": "AUD", "NZ": "NZD", "HK": "HKD"}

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
        # one row per trading day (Mon-Fri), labelled by its 00:00 UTC close
        # (Tue-Sat); Sunday evening's few hours fold into Monday
        keep = c.notna() & c.index.dayofweek.isin([1, 2, 3, 4, 5])
        close[sym], cost[sym] = c[keep], (sp[keep] / 2)
    close = pd.DataFrame(close).dropna(how="all").ffill()
    cost = pd.DataFrame(cost).reindex(close.index).ffill()
    return {"close": close, "half_spread": cost}


def policy_rates(path: Path = RATES_CSV) -> pd.DataFrame:
    """Monthly BIS central-bank policy rates in % per currency, indexed by the
    first day the value could be known (the month *after* it applies)."""
    df = pd.read_csv(path)
    df["ccy"] = df["area"].map(AREA_CCY)
    wide = df.pivot(index="month", columns="ccy", values="rate")
    wide.index = (pd.PeriodIndex(wide.index, freq="M") + 1).to_timestamp().tz_localize("UTC")
    return wide.sort_index()


def daily_rates(index: pd.DatetimeIndex, path: Path = RATES_CSV) -> pd.DataFrame:
    r = policy_rates(path)
    return r.reindex(r.index.union(index)).ffill().reindex(index)


def pair_carry(index: pd.DatetimeIndex, pairs, rates: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Interest earned per unit of long notional over each row's calendar days."""
    rates = daily_rates(index) if rates is None else rates
    days = pd.Series(index, index=index).diff().dt.days.fillna(1).values[:, None]
    out = {}
    for p in pairs:
        b, q = p.split("_")
        out[p] = (rates.get(b, 0.0) - rates.get(q, 0.0)) / 100 / 365
    return pd.DataFrame(out, index=index).fillna(0.0) * days


def _vol(rets: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    return rets.rolling(window, min_periods=window // 2).std() * np.sqrt(TRADING_DAYS)


def _run(weights: pd.DataFrame, rets: pd.DataFrame, half_spread: pd.DataFrame, rebalance: int,
         carry: bool = True, markup: float = 0.01):
    """Hold ``weights`` (set at day t's close, rebalanced every ``rebalance``
    days) over day t+1. Returns (daily net return, daily cost, turnover).
    Cost includes the spread and the broker financing markup; net includes
    carry when ``carry``."""
    w = weights.copy()
    keep = np.zeros(len(w), dtype=bool)
    keep[::rebalance] = True
    w[~keep] = np.nan
    w = w.ffill().fillna(0.0)
    turnover = w.diff().abs().fillna(w.abs())
    cost = (turnover * half_spread.reindex(w.index).fillna(0)).sum(axis=1)
    held = w.shift(1).fillna(0.0)
    gross = (held * rets).sum(axis=1)
    if carry:
        days = pd.Series(w.index, index=w.index).diff().dt.days.fillna(1)
        gross = gross + (held * pair_carry(w.index, w.columns)).sum(axis=1)
        cost = cost + held.abs().sum(axis=1) * markup / 365 * days
    return gross - cost, cost, turnover.sum(axis=1)


def tsmom(panel, lookback: int = 126, rebalance: int = 5, target_vol: float = 0.10, carry: bool = True):
    close = panel["close"]
    rets = close.pct_change()
    sig = np.sign(close.pct_change(lookback))
    n = close.shape[1]
    w = sig * (target_vol / np.sqrt(n)) / _vol(rets)
    return _run(w.clip(-3, 3), rets, panel["half_spread"], rebalance, carry)


def xsmom(panel, lookback: int = 63, rebalance: int = 5, n: int = 2, target_vol: float = 0.10,
          carry: bool = True):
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
    return _run(pair_w.clip(-3, 3), rets, panel["half_spread"][pair_w.columns], rebalance, carry)


def _top_bottom(score: pd.DataFrame, n: int) -> pd.DataFrame:
    ranks = score.rank(axis=1, ascending=False, method="first")
    k = score.notna().sum(axis=1)
    w = ranks.le(n).astype(float) - ranks.gt(k.values[:, None] - n).astype(float)
    return w.where(score.notna(), 0.0)


def _currency_book(panel, cur_w: pd.DataFrame, rebalance: int, target_vol: float, n: int):
    close = panel["close"]
    pair_w = pd.DataFrame({p: cur_w[c] * s for c, (p, s) in USD_LEGS.items() if p in close and c in cur_w},
                          index=close.index)
    rets = close[pair_w.columns].pct_change()
    pair_w = pair_w * (target_vol / np.sqrt(2 * n)) / _vol(rets)
    return _run(pair_w.clip(-3, 3), rets, panel["half_spread"][pair_w.columns], rebalance)


def carry_trade(panel, n: int = 2, rebalance: int = 21, mom_filter: int = 0, target_vol: float = 0.10):
    """Long the ``n`` highest-rate currencies, short the ``n`` lowest (USD
    included in the ranking). With ``mom_filter`` > 0, drop a leg whose
    currency has moved against the position over that many days: carry
    trades lose most when the high-yielder is already falling."""
    close = panel["close"]
    rates = daily_rates(close.index)
    ccys = [c for c in USD_LEGS if USD_LEGS[c][0] in close] + ["USD"]
    cur_w = _top_bottom(rates[ccys], n)
    if mom_filter:
        legs = {c: close[p] ** s for c, (p, s) in USD_LEGS.items() if p in close}
        mom = pd.DataFrame(legs).pct_change(mom_filter)
        mom["USD"] = 0.0
        cur_w = cur_w.where(np.sign(mom[ccys]).replace(0, 1) * cur_w >= 0, 0.0)
    return _currency_book(panel, cur_w.drop(columns="USD"), rebalance, target_vol, n)
