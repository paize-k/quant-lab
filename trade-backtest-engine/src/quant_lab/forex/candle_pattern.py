"""One adaptive candlestick pattern on EUR/USD 1-hour bars, from the
tradebydata TikTok (16 Dec 2026), which cites Orquin-Serrano, "Predictive
power of adaptive candlestick patterns in forex market. EURUSD case",
*Mathematics* 2020.

The video's rules:

1. On the EUR/USD 1-hour chart, find a **green** candle with a **big body**,
   a **long upper wick** and **almost no lower wick**, "compared with the
   candles of the last five days".
2. Buy when it closes. 3. Close one hour later, no stop and no target.
4. Don't hold trades from 17:00 to 19:00 New York (the daily rollover).

"Adaptive" means each part of the candle is ranked against the last
``lookback`` bars (5 days = 120 hourly bars) rather than against fixed
sizes:

    body = |close - open|,  upper = high - max(open, close),
    lower = min(open, close) - low
    rank(x_t) = share of the previous ``lookback`` bars with x < x_t

A signal needs close > open, rank(body) >= q_hi, rank(upper) >= q_hi and
rank(lower) <= q_lo.

Trades buy at the next bar's ask open and sell at the bid close of the
``hold``-th bar. Bars must be consecutive hours (no weekend
gap inside a trade). Returns are in basis points of price, so pairs compare.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

NY = "America/New_York"


def ranks(x: np.ndarray, lookback: int) -> np.ndarray:
    """Share of the previous ``lookback`` values strictly below x_t (NaN for the first bars)."""
    out = np.full(len(x), np.nan)
    if len(x) <= lookback:
        return out
    w = sliding_window_view(x[:-1], lookback)          # w[k] = x[k : k+lookback], previous to t = k+lookback
    out[lookback:] = (w < x[lookback:, None]).mean(axis=1)
    return out


def features(df: pd.DataFrame, lookback: int = 120) -> pd.DataFrame:
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    body, up, lo = np.abs(c - o), h - np.maximum(o, c), np.minimum(o, c) - l
    return pd.DataFrame({"green": c > o, "body": ranks(body, lookback), "upper": ranks(up, lookback),
                         "lower": ranks(lo, lookback)}, index=df.index)


def signals(df: pd.DataFrame, q_hi: float = 0.8, q_lo: float = 0.2, lookback: int = 120,
            wicks: bool = True) -> np.ndarray:
    """Bar positions whose close is a buy signal. ``wicks=False`` drops the wick tests."""
    f = features(df, lookback)
    ok = f["green"].to_numpy() & (f["body"].to_numpy() >= q_hi)
    if wicks:
        ok &= (f["upper"].to_numpy() >= q_hi) & (f["lower"].to_numpy() <= q_lo)
    return np.flatnonzero(ok)


def trades(df: pd.DataFrame, sig: np.ndarray, hold: int = 1, side: int = 1, minutes: int = 60,
           rollover: bool = True) -> pd.DataFrame:
    """bps per trade after costs (bid/ask) and at mid. Entry at bar i+1's open,
    exit at bar i+hold's close. ``df``: close-labelled UTC bars."""
    n = len(df)
    sig = np.asarray(sig, int)
    sig = sig[sig + hold < n]
    e, x = sig + 1, sig + hold
    ok = (df.index[x] - df.index[sig]) == pd.Timedelta(minutes=hold * minutes)   # consecutive bars only
    ok = np.asarray(ok)
    if rollover:
        hrs = (df.index - pd.Timedelta(minutes=minutes)).tz_convert(NY).hour.to_numpy()
        bad = np.zeros(len(sig), bool)
        for k in range(1, hold + 1):
            bad |= (hrs[sig + k] >= 17) & (hrs[sig + k] < 19)
        ok &= ~bad
    e, x = e[ok], x[ok]
    mo, mc = df["open"].to_numpy(float), df["close"].to_numpy(float)
    if side > 0:
        fill, px = df["ask_open"].to_numpy(float)[e], df["bid_close"].to_numpy(float)[x]
    else:
        fill, px = df["bid_open"].to_numpy(float)[e], df["ask_close"].to_numpy(float)[x]
    net = (px - fill) / mo[e] * 1e4 * side
    mid = (mc[x] - mo[e]) / mo[e] * 1e4 * side
    return pd.DataFrame({"bps_net": net, "bps_mid": mid}, index=df.index[e])


def same_hour_random(df: pd.DataFrame, sig: np.ndarray, rng: np.random.Generator, minutes: int = 60) -> np.ndarray:
    """For each signal, a random bar with the same New York hour (keeps the hour-of-day mix)."""
    hrs = (df.index - pd.Timedelta(minutes=minutes)).tz_convert(NY).hour.to_numpy()
    by = {h: np.flatnonzero(hrs == h) for h in np.unique(hrs)}
    return np.sort(np.array([rng.choice(by[hrs[i]]) for i in sig], int)) if len(sig) else np.array([], int)
