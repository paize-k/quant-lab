"""Overnight-range breakout on gold (the "12 exact rules" TikTok, Dec 2026).

A viewer's gold strategy shown by @thequantbuilder / quantlabs, as 12 rules:

    01 range 00:00-05:55 UTC        02 decide at the 06:00 open
    03 candle = direction           04 61-day trend
    05 body 0.30+                   06 range < 3.4x typical
    07 still inside                 08 score 1+   (never explained: left out)
    09 stop order                   10 SL 0.75 R
    11 TP 3x risk                   12 lock at +2

How each is read here (M5 candles, close-labelled UTC, so a bar's open time
is its label minus 5 minutes):

* Overnight range: high H and low L of the mid prices of the bars that open
  00:00-05:55. Width W = H - L. Days with fewer than 60 of the 72 bars skip.
* The 06:00 candle (opens 06:00) sets the direction d = sign(close - open).
* Trend: the last daily close before today against the one ``trend`` trading
  days before it; it must point the same way as d.
* Body: |close - open| / (high - low) of the 06:00 candle >= ``body``.
* Range filter: W < ``mult`` x the median W of the previous 20 days.
* Still inside: the 06:00 candle closes inside [L, H].
* Position: how far the close sits towards the breakout side,
  (close - L) / W for longs, (H - close) / W for shorts, >= ``pos``.
* Entry: a stop order at H (buy, filled on the ask) or L (sell, on the bid),
  live from 06:05 until 12:00 UTC. A gap through the level fills at the open.
* Stop: ``sl`` x W from the fill (the "R" in "SL 0.75 R" read as the range).
  Target ``rr`` x the stop distance (3R).
* Lock: once price has gone ``lock_at`` x stop in favour (+2R), the stop
  moves to ``lock_to`` x stop in profit (+1R). Out at 21:00 UTC at the latest.
* Same-bar stop and target count as the stop. On the fill bar only the stop
  is checked.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd

RANGE_END_H, DECIDE_H, EXPIRY_H, FLAT_H = 6, 6, 12, 21


@dataclass
class Days:
    """One row per UTC day with a usable overnight range and 06:00 candle."""
    table: pd.DataFrame          # date, H, L, W, o, h, l, c, d, body, typ, pos, trend_ret
    start: np.ndarray            # first bar index after the 06:00 candle (opens 06:05)
    expiry: np.ndarray           # last bar index on which the stop order may fill
    flat: np.ndarray             # last bar index of the day's trading window


def build_days(df: pd.DataFrame, minutes: int = 5, typ_n: int = 20, min_bars: int = 60) -> Days:
    opent = df.index - pd.Timedelta(minutes=minutes)
    day = opent.normalize()
    hour = opent.hour + opent.minute / 60.0
    mid_c = df["close"].to_numpy(float)
    rows, start, expiry, flat = [], [], [], []
    pos = np.arange(len(df))
    # last close of every calendar day, for the trend filter
    daily_close = pd.Series(mid_c, index=day).groupby(level=0).last()
    for dt, idx in pd.Series(pos, index=day).groupby(level=0):
        ix = idx.to_numpy()
        hr = hour[ix]
        night = ix[hr < RANGE_END_H]
        first = ix[(hr >= DECIDE_H) & (hr < DECIDE_H + minutes / 60.0)]
        after = ix[(hr >= DECIDE_H + minutes / 60.0) & (hr < FLAT_H)]
        if len(night) < min_bars or len(first) != 1 or len(after) == 0:
            continue
        H = float(df["high"].iloc[night].max())
        L = float(df["low"].iloc[night].min())
        f = first[0]
        o, h, l, c = (float(df[k].iloc[f]) for k in ("open", "high", "low", "close"))
        ent = after[hour[after] < EXPIRY_H]
        rows.append({"date": dt, "H": H, "L": L, "W": H - L, "o": o, "h": h, "l": l, "c": c})
        start.append(after[0])
        expiry.append(ent[-1] if len(ent) else after[0] - 1)
        flat.append(after[-1])
    t = pd.DataFrame(rows)
    if t.empty:
        return Days(t, np.array([], int), np.array([], int), np.array([], int))
    t["d"] = np.sign(t["c"] - t["o"]).astype(int)
    rng = (t["h"] - t["l"]).replace(0, np.nan)
    t["body"] = ((t["c"] - t["o"]).abs() / rng).fillna(0.0)
    t["typ"] = t["W"].shift(1).rolling(typ_n, min_periods=typ_n).median()
    W = t["W"].replace(0, np.nan)
    t["pos"] = np.where(t["d"] > 0, (t["c"] - t["L"]) / W, (t["H"] - t["c"]) / W)
    t["inside"] = (t["c"] <= t["H"]) & (t["c"] >= t["L"])
    # previous day's close as of each date (the close known before today's 00:00)
    prev = daily_close.shift(1).reindex(t["date"]).to_numpy()
    t["prev_close"] = prev
    return Days(t, np.array(start), np.array(expiry), np.array(flat))


def trend_sign(days: Days, n: int) -> np.ndarray:
    """sign(prev close - prev close n trading days earlier), on the days table."""
    p = days.table["prev_close"]
    return np.sign(p - p.shift(n)).fillna(0).astype(int).to_numpy()


def mask(days: Days, body: float, mult: float, trend: int, pos: float) -> np.ndarray:
    t = days.table
    return ((t["d"] != 0) & (t["body"] >= body) & (t["W"] < mult * t["typ"]) & t["inside"]
            & (t["pos"] >= pos) & (trend_sign(days, trend) == t["d"]) & (t["W"] > 0)).to_numpy()


def _trade(eo, eh, el, xo, xh, xl, xc, d, trig, dist, rr, lock_at, lock_to, n_entry) -> tuple:
    """One stop-order trade on arrays of the bars after the decision candle.

    e* are the prices the entry fills on (ask for buys, bid for sells), x* the
    prices exits fill on (the other side). Returns (filled, r, entry_i, exit_i).
    """
    n = len(xc)
    for i in range(min(n_entry, n)):
        hit = eh[i] >= trig if d > 0 else el[i] <= trig
        if not hit:
            continue
        fill = max(eo[i], trig) if d > 0 else min(eo[i], trig)
        stop, tgt = fill - d * dist, fill + d * rr * dist
        locked = False
        if (xl[i] <= stop) if d > 0 else (xh[i] >= stop):
            return True, d * (stop - fill) / dist, i, i
        for j in range(i + 1, n):
            o, hi, lo = xo[j], xh[j], xl[j]
            if d > 0:
                if o <= stop:
                    return True, (o - fill) / dist, i, j
                if lo <= stop:
                    return True, (stop - fill) / dist, i, j
                if o >= tgt:
                    return True, (o - fill) / dist, i, j
                if hi >= tgt:
                    return True, (tgt - fill) / dist, i, j
                if not locked and hi >= fill + lock_at * dist:
                    stop, locked = fill + lock_to * dist, True
            else:
                if o >= stop:
                    return True, (fill - o) / dist, i, j
                if hi >= stop:
                    return True, (fill - stop) / dist, i, j
                if o <= tgt:
                    return True, (fill - o) / dist, i, j
                if lo <= tgt:
                    return True, (fill - tgt) / dist, i, j
                if not locked and lo <= fill - lock_at * dist:
                    stop, locked = fill - lock_to * dist, True
        return True, d * (xc[n - 1] - fill) / dist, i, n - 1
    return False, np.nan, -1, -1


def simulate(df: pd.DataFrame, days: Days, d: np.ndarray, sl: float, rr: float = 3.0,
             lock_at: float = 2.0, lock_to: float = 1.0) -> pd.DataFrame:
    """Every day's breakout trade in direction ``d`` (one per day row; 0 = none).

    Returns per day: filled, r_net (bid/ask fills), r_mid (mid fills), entry
    and exit bar indexes.
    """
    P: Dict[str, np.ndarray] = {k: df[k].to_numpy(float) for k in df.columns
                                if k.split("_")[-1] in ("open", "high", "low", "close")}
    t = days.table
    out = {"filled": np.zeros(len(t), bool), "r_net": np.full(len(t), np.nan),
           "r_mid": np.full(len(t), np.nan), "e": np.full(len(t), -1), "x": np.full(len(t), -1)}
    for k in range(len(t)):
        dk = int(d[k])
        if dk == 0 or not t["W"].iat[k] > 0:
            continue
        a, b = days.start[k], days.flat[k] + 1
        n_entry = days.expiry[k] - a + 1
        trig = t["H"].iat[k] if dk > 0 else t["L"].iat[k]
        dist = sl * t["W"].iat[k]
        ent, ext = ("ask", "bid") if dk > 0 else ("bid", "ask")
        f, r, i, j = _trade(P[f"{ent}_open"][a:b], P[f"{ent}_high"][a:b], P[f"{ent}_low"][a:b],
                            P[f"{ext}_open"][a:b], P[f"{ext}_high"][a:b], P[f"{ext}_low"][a:b],
                            P[f"{ext}_close"][a:b], dk, trig, dist, rr, lock_at, lock_to, n_entry)
        if not f:
            continue
        _, rm, _, _ = _trade(P["open"][a:b], P["high"][a:b], P["low"][a:b], P["open"][a:b], P["high"][a:b],
                             P["low"][a:b], P["close"][a:b], dk, trig, dist, rr, lock_at, lock_to, n_entry)
        out["filled"][k], out["r_net"][k], out["r_mid"][k] = True, r, rm
        out["e"][k], out["x"][k] = a + i, a + j
    return pd.DataFrame(out, index=t["date"])
