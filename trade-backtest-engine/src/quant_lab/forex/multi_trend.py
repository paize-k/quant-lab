"""Multi-asset time-series momentum (trend following) on OANDA CFDs, daily.

Moskowitz, Ooi & Pedersen (2012, *JFE*) and Hurst, Ooi & Pedersen (2017,
*JPM*, "A Century of Evidence on Trend-Following Investing"): in each market,
go long if its own past return is positive and short if negative, size every
market to the same volatility, hold all of them at once.

    signal_i(t)  = sign(close_i(t) / close_i(t - L) - 1)       L = 21, 63, 126 or 252 days
                   or the mean of the 21/63/252-day signs ("blend", as in HOP 2017)
    weight_i(t)  = signal_i(t) * (0.40 / vol_i(t)) / N(t)       vol = 60-day realised, annualised
                   clipped to +-10/N; N(t) = markets with enough history

Weights are set at a day's close and changed only every ``rebalance`` days.

**What a CFD position earns per day** (``days`` = calendar days in the step):

* index and spot-metal CFDs: price return, minus the instrument currency's
  policy rate (longs pay it, shorts receive it), plus an assumed dividend
  yield on index CFDs, minus a broker markup on |notional|
* futures-based CFDs (bonds, oil, gas, copper, grains, sugar): price return
  minus the markup only; OANDA prices them off the active future plus a basis
  rate, so the price already nets out funding (OANDA financing page, Dec 2026)
* FX: price return plus the base-minus-quote policy-rate difference (carry),
  minus a markup on |notional|
* every change of weight pays half the bid/ask spread on the amount traded.

Policy rates: BIS monthly, lagged a month (``data/policy_rates_bis_2004.csv``).
Dividend yields are long-run averages, an approximation (DAX is a
total-return index, so 0). Markups: OANDA publishes a 2.5% admin fee on index, commodity and bond
CFDs and 1.0% on most FX pairs (financing-costs pages, Dec 2026); the FX fee
can be split unevenly between long and short sides.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from quant_lab.forex.momentum import TRADING_DAYS, daily_rates

RATES_LONG = Path(__file__).resolve().parent / "data" / "policy_rates_bis_2004.csv"

INDICES = {"SPX500_USD": 1.8, "NAS100_USD": 0.9, "US30_USD": 2.0, "DE30_EUR": 0.0, "UK100_GBP": 3.5,
           "JP225_USD": 1.8, "FR40_EUR": 2.8, "EU50_EUR": 3.0, "AU200_AUD": 4.0, "HK33_HKD": 3.5}
COMMODITIES = ["XAU_USD", "XAG_USD", "XPT_USD", "BCO_USD", "WTICO_USD", "NATGAS_USD", "XCU_USD",
               "CORN_USD", "WHEAT_USD", "SOYBN_USD", "SUGAR_USD"]
BONDS = ["USB02Y_USD", "USB05Y_USD", "USB10Y_USD", "USB30Y_USD", "DE10YB_EUR", "UK10YB_GBP"]
# OANDA prices these off the active future (plus a basis rate that offsets rolls), so the
# price already behaves like a futures excess return; financing is basis +- 2.5% admin
# fee, i.e. no separate policy-rate term here. Gold, silver and platinum are spot (tom-next).
FUTURES_BASED = set(BONDS) | {"BCO_USD", "WTICO_USD", "NATGAS_USD", "XCU_USD", "CORN_USD", "WHEAT_USD",
                              "SOYBN_USD", "SUGAR_USD"}
FX = ["EUR_USD", "GBP_USD", "USD_JPY", "USD_CHF", "AUD_USD", "USD_CAD", "NZD_USD", "EUR_GBP", "EUR_JPY",
      "EUR_CHF", "EUR_AUD", "EUR_CAD", "EUR_NZD", "GBP_JPY", "GBP_CHF", "GBP_AUD", "GBP_CAD", "GBP_NZD",
      "AUD_JPY", "AUD_CHF", "AUD_CAD", "AUD_NZD", "CAD_JPY", "CAD_CHF", "CHF_JPY", "NZD_JPY", "NZD_CHF", "NZD_CAD"]


def asset_class(sym: str) -> str:
    if sym in INDICES:
        return "index"
    if sym in COMMODITIES:
        return "commodity"
    if sym in BONDS:
        return "bond"
    return "fx"


def panel(frames: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """Daily mid closes and half spreads (fraction of price) on a Mon-Fri grid,
    labelled by the bar's close. No forward fill before an instrument starts."""
    close, half = {}, {}
    for sym, df in frames.items():
        c = df["close"].resample("1D", label="right", closed="right").last()
        h = ((df["ask_close"] - df["bid_close"]) / df["close"] / 2).resample("1D", label="right", closed="right").median()
        close[sym], half[sym] = c, h
    close = pd.DataFrame(close)
    # one row per trading day, labelled by its 00:00 UTC close (Tue-Sat); OANDA's
    # short Sunday-evening candle closes Monday 00:00 and folds into Monday's row
    close = close[close.index.dayofweek.isin([1, 2, 3, 4, 5])].dropna(how="all")
    close = close.ffill()          # holidays: carry the last close (zero return), still NaN before the start
    half = pd.DataFrame(half).reindex(close.index).ffill()
    return {"close": close, "half_spread": half}


def carry_and_funding(index: pd.DatetimeIndex, syms, rates: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """What one unit of long notional earns per row from rates and dividends,
    before the markup (negative = a long pays)."""
    rates = daily_rates(index, RATES_LONG) if rates is None else rates
    rates = rates.fillna(0.0)
    days = pd.Series(index, index=index).diff().dt.days.fillna(1).to_numpy()
    out = {}
    for s in syms:
        a, b = s.split("_")[0], s.split("_")[-1]
        if asset_class(s) == "fx":
            r = rates.get(a, 0.0) - rates.get(b, 0.0)
        elif s in FUTURES_BASED:
            r = 0.0
        else:
            r = -rates.get(b, 0.0) + INDICES.get(s, 0.0)
        out[s] = np.broadcast_to(np.asarray(r, float), days.shape) / 100 / 365 * days
    return pd.DataFrame(out, index=index)


def signal(close: pd.DataFrame, lookback) -> pd.DataFrame:
    if lookback == "blend":
        return sum(np.sign(close.pct_change(L, fill_method=None)) for L in (21, 63, 252)) / 3
    return np.sign(close.pct_change(lookback, fill_method=None))


def book(p, lookback=252, rebalance=5, mode="follow", syms=None, markup=None, rng=None,
         per_asset_vol=0.40):
    """Returns (daily net return, daily cost incl. markup, weights). ``mode``:
    follow, fade, long (same sizing, always long), coin (random sign at each
    rebalance). ``markup``: dict class -> annual markup, default index/
    commodity/bond 2.5%, fx 1.0%."""
    markup = markup or {"index": 0.025, "commodity": 0.025, "bond": 0.025, "fx": 0.01}
    close = p["close"] if syms is None else p["close"][[s for s in syms if s in p["close"]]]
    rets = close.pct_change(fill_method=None)
    vol = rets.rolling(60, min_periods=40).std() * np.sqrt(TRADING_DAYS)
    sig = signal(close, lookback)
    if mode == "fade":
        sig = -sig
    elif mode == "long":
        sig = sig.abs().where(sig.isna(), 1.0)
    ok = vol.notna() & sig.notna() & (vol > 0)
    n = ok.sum(axis=1).replace(0, np.nan)
    w = (sig * per_asset_vol / vol).where(ok, 0.0).div(n, axis=0)
    cap = (10.0 / n).to_numpy()[:, None]
    w = pd.DataFrame(np.clip(w.to_numpy(), -cap, cap), index=w.index, columns=w.columns)
    keep = np.zeros(len(w), dtype=bool)
    keep[::rebalance] = True
    w[~keep] = np.nan
    w = w.ffill().fillna(0.0)
    if mode == "coin":
        flips = pd.DataFrame(rng.choice([-1.0, 1.0], size=w.shape), index=w.index, columns=w.columns)
        flips[~keep] = np.nan
        w = w.abs() * flips.ffill().fillna(1.0)
    turnover = w.diff().abs().fillna(w.abs())
    cost = (turnover * p["half_spread"].reindex(columns=w.columns).fillna(0)).sum(axis=1)
    held = w.shift(1).fillna(0.0)
    days = pd.Series(w.index, index=w.index).diff().dt.days.fillna(1)
    mk = pd.Series({s: markup[asset_class(s)] for s in w.columns})
    cost = cost + (held.abs() * mk).sum(axis=1) / 365 * days
    gross = (held * rets.fillna(0.0)).sum(axis=1) + (held * carry_and_funding(w.index, w.columns)).sum(axis=1)
    return gross - cost, cost, w
