"""RSI + rising standard deviation momentum (Praise's gold setup, Dec 2026).

The idea as Praise trades it by hand on XAU/USD:

* RSI spiking towards or above 70 while the standard deviation of price is
  rising: buy.
* RSI falling while the standard deviation is rising: sell.

The reading: a rising standard deviation means volatility is expanding, so a
strong RSI move is the start of a push, not a stretched market about to snap
back.

As rules, on closed bars only (signal at bar t, entry at the open of t+1):

* ``rsi``: Wilder RSI(14) of the mid close (exponential smoothing with
  alpha = 1/14).
* ``std``: sample standard deviation of the last ``std_n`` mid closes.
* ``rising``: ``std[t] > std[t - rise]``.
* buy:  RSI crosses up through ``level`` (``rsi[t-1] < level <= rsi[t]``) and
  ``rising``.
* sell: RSI crosses down through ``100 - level`` and ``rising``.

Orders: market at the next bar's open (buys pay the ask, sells hit the bid).
Stop ``stop_atr`` x ATR(14) of the timeframe away from the fill (or a fixed
``stop_price`` distance in dollars), target ``rr`` x the stop distance, and a
time exit after ``max_minutes``. One trade at a time. The stop is checked
before the target on every bar, including the entry bar (pessimistic).

Everything is vectorised over a whole OANDA bid/ask candle file except the
trade loop, which walks the bars of one trade at a time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    rs = up / dn.replace(0, np.nan)
    out = 100 - 100 / (1 + rs)
    return out.where(dn > 0, 100.0).where(up.notna())


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    prev = df["close"].shift()
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev).abs(), (df["low"] - prev).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def signals(df: pd.DataFrame, level: float = 70.0, std_n: int = 20, rise: int = 3, rsi_n: int = 14,
            use_std: bool = True) -> np.ndarray:
    """+1 buy, -1 sell, 0 nothing, for each closed bar (mid prices)."""
    c = df["close"]
    r = rsi(c, rsi_n)
    sd = c.rolling(std_n).std()
    rising = (sd > sd.shift(rise)).to_numpy() if use_std else np.ones(len(df), dtype=bool)
    rv, rp = r.to_numpy(), r.shift().to_numpy()
    buy = (rp < level) & (rv >= level) & rising
    sell = (rp > 100 - level) & (rv <= 100 - level) & rising
    out = np.zeros(len(df), dtype=np.int64)
    out[buy & ~sell] = 1
    out[sell & ~buy] = -1
    return out


@dataclass
class Book:
    """The arrays a simulation needs, built once per candle file."""
    ts: pd.DatetimeIndex
    mid: Dict[str, np.ndarray]
    bid: Dict[str, np.ndarray]
    ask: Dict[str, np.ndarray]
    atr: np.ndarray
    minutes: int

    @classmethod
    def from_frame(cls, df: pd.DataFrame, minutes: int) -> "Book":
        f = ("open", "high", "low", "close")
        return cls(df.index, {k: df[k].to_numpy(float) for k in f},
                   {k: df[f"bid_{k}"].to_numpy(float) for k in f},
                   {k: df[f"ask_{k}"].to_numpy(float) for k in f},
                   atr(df).to_numpy(), minutes)

    @property
    def n(self) -> int:
        return len(self.ts)


@dataclass
class Trades:
    sig: np.ndarray      # signal bar
    e: np.ndarray        # entry bar
    x: np.ndarray        # exit bar
    d: np.ndarray        # +1 / -1
    risk: np.ndarray     # stop distance, price
    r_net: np.ndarray    # R after the spread (bid/ask fills)
    r_mid: np.ndarray    # R at mid, same exits

    def __len__(self) -> int:
        return len(self.e)


def _exit(h, l, o, c, d, stop, tgt):  # noqa: E741
    """Index into the slice and exit price; stop first, gaps fill at the open."""
    if d == 1:
        hs, ht = l <= stop, h >= tgt
    else:
        hs, ht = h >= stop, l <= tgt
    js = int(np.argmax(hs)) if hs.any() else 1 << 30
    jt = int(np.argmax(ht)) if ht.any() else 1 << 30
    if js == jt == 1 << 30:
        return len(c) - 1, c[-1]
    if js <= jt:
        return js, (o[js] if js > 0 and d * (o[js] - stop) < 0 else stop)
    return jt, (o[jt] if jt > 0 and d * (o[jt] - tgt) > 0 else tgt)


def simulate(book: Book, sig: np.ndarray, stop_atr: float = 1.0, stop_price: Optional[float] = None,
             rr: float = 1.5, max_minutes: int = 60, one_at_a_time: bool = True) -> Trades:
    """Trade every non-zero entry of ``sig`` (signal at bar t, fill at t+1)."""
    hold = max(1, int(round(max_minutes / book.minutes)))
    idx = np.flatnonzero(sig)
    out = {k: [] for k in ("sig", "e", "x", "d", "risk", "r_net", "r_mid")}
    busy_until = -1
    m, b, a = book.mid, book.bid, book.ask
    gap_limit = 3 * book.minutes * 60e9          # no entry across a weekend or halt
    tsv = book.ts.asi8
    for t in idx:
        e = t + 1
        if e >= book.n or (one_at_a_time and t < busy_until):
            continue
        if tsv[e] - tsv[t] > gap_limit:
            continue
        d = int(sig[t])
        dist = stop_price if stop_price is not None else stop_atr * book.atr[t]
        if not np.isfinite(dist) or dist <= 0:
            continue
        cap = min(book.n - 1, e + hold - 1)
        # fills: buys at the ask, sells at the bid; exits on the other side
        fill = a["open"][e] if d == 1 else b["open"][e]
        side = b if d == 1 else a
        stop, tgt = fill - d * dist, fill + d * rr * dist
        j, px = _exit(side["high"][e:cap + 1], side["low"][e:cap + 1], side["open"][e:cap + 1],
                      side["close"][e:cap + 1], d, stop, tgt)
        mfill = m["open"][e]
        mstop, mtgt = mfill - d * dist, mfill + d * rr * dist
        _, mpx = _exit(m["high"][e:cap + 1], m["low"][e:cap + 1], m["open"][e:cap + 1],
                       m["close"][e:cap + 1], d, mstop, mtgt)
        out["sig"].append(t), out["e"].append(e), out["x"].append(e + j), out["d"].append(d)
        out["risk"].append(dist)
        out["r_net"].append(d * (px - fill) / dist)
        out["r_mid"].append(d * (mpx - mfill) / dist)
        busy_until = e + j
    return Trades(*(np.array(out[k], dtype=float if k in ("risk", "r_net", "r_mid") else np.int64)
                    for k in ("sig", "e", "x", "d", "risk", "r_net", "r_mid")))


def random_signals(n: int, count: int, d: np.ndarray, rng: np.random.Generator, warmup: int = 60) -> np.ndarray:
    """``count`` signals at random bars, with directions drawn from ``d``."""
    sig = np.zeros(n, dtype=np.int64)
    if count == 0 or n <= warmup + 2:
        return sig
    bars = rng.choice(np.arange(warmup, n - 1), size=min(count, n - warmup - 1), replace=False)
    sig[bars] = rng.choice(d, size=len(bars)) if len(d) else 1
    return sig


def daily_dollars(book: Book, t: Trades, lots: float, oz_per_lot: float = 100.0,
                  day_limit: Optional[float] = None) -> pd.Series:
    """Dollar P&L per UTC day at a fixed lot size, using each trade's R x stop
    distance. With ``day_limit``, trading stops for the day once the day's
    loss reaches the limit (the trade that crosses it still counts)."""
    if not len(t):
        return pd.Series(dtype=float)
    pnl = t.r_net * t.risk * lots * oz_per_lot
    days = (book.ts[t.e] - pd.Timedelta(seconds=1)).normalize()
    s = pd.Series(pnl, index=days)
    if day_limit is None:
        return s.groupby(level=0).sum()
    out = {}
    for day, g in s.groupby(level=0):
        run = 0.0
        for v in g.to_numpy():
            run += v
            if run <= -day_limit:
                break
        out[day] = run
    return pd.Series(out)
