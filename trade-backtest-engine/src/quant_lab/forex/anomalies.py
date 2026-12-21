"""Calendar, mean-reversion, volatility and carry anomalies on OANDA CFDs,
from the research shortlist (21 Dec 2026). Each returns a daily return
series (fraction of equity) after the spread and OANDA-style financing.

* ``session_bars``: cash-session daily bars (open, high, low, close, bid/ask
  at the close) built from 5-minute bars in the market's own time zone.
* ``hold_returns``: hold a weight from one row's close to the next; pays half
  the spread on every change and financing on every night held.
* ``turn_of_month``: long from the close ``start`` trading days before month
  end to the close ``end`` trading days into the new month (Ariel 1987;
  Lakonishok & Smidt 1988; McConnell & Xu 2008).
* ``ibs_rsi``: long after a weak close, IBS = (close - low) / (high - low)
  below a level, or 2-day RSI below a level; out when IBS / RSI recovers or
  after ``max_days`` (Connors & Alvarez 2009; practitioner evidence).
  Optional 200-day moving-average filter.
* ``vol_managed``: hold the market with weight c / (last month's realised
  variance or volatility), capped (Moreira & Muir 2017).
* ``fx_carry``: long the ``n`` highest-rate G8 currencies, short the ``n``
  lowest, through their USD pairs (Lustig, Roussanov & Verdelhan 2011).
* ``pre_fomc``: long the index from 14:00 New York the day before an FOMC
  statement to 13:50 on the day (Lucca & Moench 2015), exiting 10 minutes
  before so it respects Alpha Capital's news rule.

Index CFD financing (OANDA, Dec 2026): longs pay the quote currency's
reference rate + 2.5% admin fee, minus dividends (approximated with long-run
yields); FX pairs earn/pay the rate difference with a 1% fee.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from quant_lab.forex import intraday_mom as IM
from quant_lab.forex.multi_trend import INDICES, RATES_LONG, panel  # noqa: F401
from quant_lab.forex.momentum import daily_rates

INDEX_FEE = 0.025
FX_FEE = 0.01
G8_LEGS = {"EUR": ("EUR_USD", 1), "GBP": ("GBP_USD", 1), "AUD": ("AUD_USD", 1), "NZD": ("NZD_USD", 1),
           "JPY": ("USD_JPY", -1), "CHF": ("USD_CHF", -1), "CAD": ("USD_CAD", -1)}


# ------------------------------------------------------------ building ----
def session_bars(df: pd.DataFrame, inst: str, minutes: int = 5) -> pd.DataFrame:
    """Daily cash-session bars from close-labelled intraday bars."""
    tz, o, c = IM.SESSIONS[inst]
    start = (df.index - pd.Timedelta(minutes=minutes)).tz_convert(tz)
    m = (start.hour * 60 + start.minute).to_numpy()
    inside = (m >= o) & (m < c)
    x = df[inside].copy()
    x["day"] = start[inside].tz_localize(None).normalize()
    last_m = (start[inside].hour * 60 + start[inside].minute).to_numpy()
    g = x.groupby("day")
    out = pd.DataFrame({"open": g["open"].first(), "high": g["high"].max(), "low": g["low"].min(),
                        "close": g["close"].last(), "bid_close": g["bid_close"].last(),
                        "ask_close": g["ask_close"].last()})
    # the same bar as seen 5 minutes before the close, for rules that must
    # decide before they trade at the close
    early = x[last_m < c - minutes]
    ge = early.groupby("day")
    out["d_high"], out["d_low"], out["d_close"] = ge["high"].max(), ge["low"].min(), ge["close"].last()
    # keep only days whose last bar is the one ending at the cash close
    ends = pd.Series(last_m, index=x["day"]).groupby(level=0).max()
    out = out[ends.reindex(out.index) == c - minutes]
    return out[out.index.dayofweek < 5]


def index_funding(index: pd.DatetimeIndex, inst: str, rates: Optional[pd.DataFrame] = None) -> pd.Series:
    """Annual cost (fraction) of holding 1 unit long overnight: rate + fee - dividends."""
    ccy = inst.split("_")[-1]
    rates = daily_rates(pd.DatetimeIndex(index).tz_localize("UTC") if index.tz is None else index, RATES_LONG) \
        if rates is None else rates
    r = rates[ccy].fillna(0.0).to_numpy() / 100 if ccy in rates else np.zeros(len(index))
    return pd.Series(r + INDEX_FEE - INDICES.get(inst, 0.0) / 100, index=index)


def hold_returns(close: pd.Series, half_spread: pd.Series, weight: pd.Series, fund_annual: pd.Series) -> pd.Series:
    """``weight[t]`` is held from close t to close t+1. Returns the daily P&L
    series labelled by the day it is earned (t+1)."""
    w = weight.reindex(close.index).fillna(0.0)
    ret = close.pct_change(fill_method=None).fillna(0.0)
    held = w.shift(1).fillna(0.0)
    nights = pd.Series(close.index, index=close.index).diff().dt.days.fillna(1).to_numpy()
    fund = held * fund_annual.reindex(close.index).ffill().fillna(0.0) * nights / 365
    cost = w.diff().abs().fillna(w.abs()) * half_spread.reindex(close.index).ffill().fillna(0.0)
    return held * ret - fund - cost


# -------------------------------------------------------------- signals ----
def month_position(index: pd.DatetimeIndex):
    """Trading-day position relative to month end: -1 = last day of month,
    +1 = first day of the next month, etc. Returns (k_from_end, k_from_start)."""
    s = pd.Series(np.arange(len(index)), index=index)
    per = index.to_period("M")
    k_end = s.groupby(per).transform(lambda v: v - v.max() - 1)        # last day = -1
    k_start = s.groupby(per).transform(lambda v: v - v.min() + 1)      # first day = +1
    return k_end.to_numpy(), k_start.to_numpy()


def turn_of_month_weight(index: pd.DatetimeIndex, start: int = 1, end: int = 3) -> pd.Series:
    """Weight held from close t to close t+1: long over the last ``start``
    days of a month and the first ``end`` days of the next. Entering at the
    close of day -start-1 earns day -start's return."""
    k_end, k_start = month_position(index)
    earn = (k_end >= -start) | (k_start <= end)        # days whose return we want
    return pd.Series(earn.astype(float), index=index).shift(-1).fillna(0.0)


def rsi(close: pd.Series, n: int = 2) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def mean_reversion_weight(bars: pd.DataFrame, rule: str = "ibs", entry: float = 0.2, exit_: float = 0.7,
                          max_days: int = 5, ma_filter: bool = False, early: bool = False) -> pd.Series:
    """Long-only. ``rule`` ibs: enter when IBS < entry, exit when IBS > exit_.
    rsi: enter when RSI(2) < entry, exit when RSI(2) > exit_. Exit after
    ``max_days`` regardless. Decided at the close, or with ``early`` on the
    bar as it stood 5 minutes before the close (``d_*`` columns from
    ``session_bars``), so the order can actually be placed at the close."""
    if early:
        hi, lo = bars["d_high"], bars["d_low"]
        cl = bars["d_close"]
    else:
        hi, lo, cl = bars["high"], bars["low"], bars["close"]
    rng = (hi - lo).replace(0, np.nan)
    if rule == "ibs":
        x = ((cl - lo) / rng).to_numpy()
    elif early:
        # RSI(2) of the real closes up to yesterday plus today's 15:55 price
        x = np.array([rsi(pd.concat([bars["close"].iloc[max(0, i - 30):i], cl.iloc[i:i + 1]])).iloc[-1]
                      for i in range(len(bars))])
    else:
        x = rsi(cl).to_numpy()
    ok = np.ones(len(bars), bool)
    if ma_filter:
        ma = bars["close"].rolling(200, min_periods=200).mean()
        ok = ((cl > ma.shift(1)) if early else (bars["close"] > ma)).to_numpy()
    w = np.zeros(len(bars))
    held = 0
    for i in range(len(bars)):
        if held:
            held += 1
            if not np.isnan(x[i]) and (x[i] > exit_ or held > max_days):
                held = 0
        elif ok[i] and not np.isnan(x[i]) and x[i] < entry:
            held = 1
        w[i] = 1.0 if held else 0.0
    return pd.Series(w, index=bars.index)


def vol_managed_weight(close: pd.Series, kind: str = "var", window: int = 21, target: float = 0.15,
                       cap: float = 2.0, rebalance: int = 21) -> pd.Series:
    r = close.pct_change(fill_method=None)
    v = r.rolling(window, min_periods=window).std() * np.sqrt(260)
    w = (target / v) ** 2 if kind == "var" else target / v
    w = w.clip(upper=cap)
    keep = np.zeros(len(w), bool)
    keep[::rebalance] = True
    return w.where(keep).ffill().fillna(0.0)


def fx_carry_weights(close: pd.DataFrame, rates: pd.DataFrame, n: int = 2, rebalance: int = 21,
                     mom_filter: int = 0) -> pd.DataFrame:
    """Currency weights (+1 long / -1 short, USD in the ranking) mapped onto
    USD pairs; each leg sized to 1/(2n) of equity before vol scaling."""
    ccys = [c for c, (p, _) in G8_LEGS.items() if p in close] + ["USD"]
    r = rates.reindex(close.index).ffill()[ccys]
    ranks = r.rank(axis=1, ascending=False, method="first")
    k = r.notna().sum(axis=1).to_numpy()[:, None]
    cur = ranks.le(n).astype(float) - ranks.gt(k - n).astype(float)
    if mom_filter:
        legs = pd.DataFrame({c: close[p] ** s for c, (p, s) in G8_LEGS.items() if p in close})
        mom = legs.pct_change(mom_filter, fill_method=None)
        mom["USD"] = 0.0
        cur = cur.where(np.sign(mom[ccys]).replace(0, 1) * cur >= 0, 0.0)
    pw = pd.DataFrame({p: cur[c] * s for c, (p, s) in G8_LEGS.items() if p in close}, index=close.index) / (2 * n)
    keep = np.zeros(len(pw), bool)
    keep[::rebalance] = True
    return pw.where(pd.Series(keep, index=pw.index), np.nan).ffill().fillna(0.0)


def fx_book(close: pd.DataFrame, half: pd.DataFrame, w: pd.DataFrame, rates: pd.DataFrame) -> pd.Series:
    ret = close[w.columns].pct_change(fill_method=None).fillna(0.0)
    held = w.shift(1).fillna(0.0)
    days = pd.Series(close.index, index=close.index).diff().dt.days.fillna(1).to_numpy()[:, None]
    rr = rates.reindex(close.index).ffill().fillna(0.0)
    carry = pd.DataFrame({p: (rr.get(p[:3], 0.0) - rr.get(p[4:], 0.0)) / 100 for p in w.columns}, index=close.index)
    fin = (held * carry - held.abs() * FX_FEE) * days / 365
    cost = (w.diff().abs().fillna(w.abs()) * half[w.columns].fillna(0.0))
    return (held * ret + fin - cost).sum(axis=1)


def window_trades(df: pd.DataFrame, inst: str, days, entry_min: int = 14 * 60, exit_min: int = 13 * 60 + 50,
                  minutes: int = 5) -> pd.DataFrame:
    """Long from the open of the bar starting at ``entry_min`` (local) on the
    trading day before each date in ``days`` to the close of the bar ending at
    ``exit_min`` on that date. bps of price at bid/ask, minus one night's
    index financing."""
    tz = IM.SESSIONS[inst][0]
    d = IM.daily_points(df, inst, [entry_min, exit_min], minutes)
    d = d.sort_index()
    pos = {k: i for i, k in enumerate(d.index)}
    fund = index_funding(pd.DatetimeIndex(d.index).tz_localize("UTC"), inst).to_numpy()
    rows = []
    for day in pd.DatetimeIndex(days):
        day = day.normalize()
        if day not in pos or pos[day] == 0:
            continue
        i = pos[day]
        prev = d.index[i - 1]
        a, b = d.iloc[i - 1][f"ao{entry_min}"], d.iloc[i][f"bc{exit_min}"]
        ma, mb = d.iloc[i - 1][f"o{entry_min}"], d.iloc[i][f"c{exit_min}"]
        if not np.all(np.isfinite([a, b, ma, mb])):
            continue
        nights = (day - prev).days
        f = fund[i] * nights / 365 * 1e4
        rows.append({"day": day, "bps_net": (b - a) / ma * 1e4 - f, "bps_mid": (mb - ma) / ma * 1e4})
    return pd.DataFrame(rows).set_index("day") if rows else pd.DataFrame(columns=["bps_net", "bps_mid"])
