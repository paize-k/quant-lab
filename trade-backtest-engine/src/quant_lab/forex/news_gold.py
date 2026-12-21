"""Trading gold (XAU/USD) around scheduled US news: follow or fade the first
move after CPI, jobs (NFP), PCE and FOMC.

Praise's idea (21 Dec 2026), "what about trading gold off of news?". Alpha
Capital's rules forbid opening or closing a trade from 5 minutes before to 5
minutes after a high-impact release, so the main grid only enters 5 or more
minutes after the release.

For one release at minute ``T`` (New York 08:30 for CPI/NFP/PCE, 14:00 for
FOMC), on close-labelled 1-minute bid/ask bars:

    pre    = mid close of the minute before T (the bar labelled T)
    move_w = mid close at T + w  -  pre          (the first move, w = 1 or 5 min)
    side   = sign(move_w) to follow, -sign(move_w) to fade
    entry  = the open of the minute starting at T + e (e >= w), on the ask
             for a buy and the bid for a sell
    exit   = the close of the minute ending at T + e + h, on the other side

So the costs are the real quotes at those minutes, including the wider
spread right after a release. Returns are basis points of price, 1x notional.

Baseline: the same rules at the same clock time on random days with no
release (``random_times``), so the "first move" there is ordinary noise.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd

NY = "America/New_York"
EVENTS_CSV = Path(__file__).resolve().parent / "data" / "us_news_events.csv"


def load_events(path: Path = EVENTS_CSV, names: Optional[Iterable[str]] = None) -> pd.DataFrame:
    ev = pd.read_csv(path)
    ev["ts"] = pd.to_datetime(ev["ts_utc"], utc=True)
    if names is not None:
        ev = ev[ev["name"].isin(list(names))]
    return ev[["ts", "name"]].reset_index(drop=True)


class Quotes:
    """Fast lookups on close-labelled 1-minute bars."""

    def __init__(self, df: pd.DataFrame, tol_min: int = 2):
        self.t = _secs(df.index)
        self.tol = tol_min * 60
        self.df = df
        self.cols = {c: df[c].to_numpy(float) for c in df.columns}

    def close_at(self, ts: np.ndarray, col: str = "close") -> np.ndarray:
        """Close of the last bar labelled <= ts (within ``tol``), else NaN."""
        i = np.searchsorted(self.t, ts, side="right") - 1
        ok = (i >= 0) & (ts - self.t[np.clip(i, 0, None)] <= self.tol)
        out = np.full(len(ts), np.nan)
        out[ok] = self.cols[col][i[ok]]
        return out

    def open_at(self, ts: np.ndarray, col: str = "open") -> np.ndarray:
        """Open of the bar that starts at ts (labelled ts + 1 min), or the first one after (within ``tol``)."""
        lab = ts + 60
        i = np.searchsorted(self.t, lab, side="left")
        n = len(self.t)
        ok = (i < n) & (self.t[np.clip(i, None, n - 1)] - lab <= self.tol)
        out = np.full(len(ts), np.nan)
        out[ok] = self.cols[col][i[ok]]
        return out


def _secs(ts: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    return pd.DatetimeIndex(ts).tz_convert("UTC").tz_localize(None).values.astype("datetime64[s]").astype(np.int64)


def trades(q: Quotes, times: pd.Series | pd.DatetimeIndex, w: int, e: int, h: int, mode: str = "follow",
           min_move_bps: float = 0.0) -> pd.DataFrame:
    """One trade per release time. ``mode``: follow, fade or long."""
    if mode not in ("follow", "fade", "long"):
        raise ValueError("mode must be follow, fade or long")
    if e < w:
        raise ValueError("entry must come after the first-move window")
    T = _secs(times)
    pre = q.close_at(T)
    post = q.close_at(T + 60 * w)
    move = (post - pre) / pre * 1e4
    side = np.sign(move)
    if mode == "fade":
        side = -side
    elif mode == "long":
        side = np.ones_like(side)
    E, X = T + 60 * e, T + 60 * (e + h)
    mo, mc = q.open_at(E), q.close_at(X)
    ask_o, bid_o = q.open_at(E, "ask_open"), q.open_at(E, "bid_open")
    ask_c, bid_c = q.close_at(X, "ask_close"), q.close_at(X, "bid_close")
    fill = np.where(side > 0, ask_o, bid_o)
    px = np.where(side > 0, bid_c, ask_c)
    ok = np.isfinite(move) & np.isfinite(fill) & np.isfinite(px) & (side != 0) & (np.abs(move) >= min_move_bps)
    out = pd.DataFrame({"move_bps": move, "side": side, "bps_mid": (mc - mo) / mo * 1e4 * side,
                        "bps_net": (px - fill) / mo * 1e4 * side, "spread_bps": (ask_o - bid_o) / mo * 1e4},
                       index=pd.DatetimeIndex(times))
    return out[ok]


def random_times(events: pd.DataFrame, rng: np.random.Generator, window_days: int = 30) -> pd.DatetimeIndex:
    """For each release, the same New York clock time on a random weekday within
    +-``window_days`` that has no release of any kind."""
    days = set(pd.DatetimeIndex(events["ts"]).tz_convert(NY).normalize().tz_localize(None).date)
    out = []
    for ts in pd.DatetimeIndex(events["ts"]).tz_convert(NY):
        for _ in range(50):
            k = int(rng.integers(-window_days, window_days + 1))
            cand = ts + pd.Timedelta(days=k)
            if k != 0 and cand.weekday() < 5 and cand.date() not in days:
                # keep the New York wall-clock time across DST changes
                cand = pd.Timestamp(pd.Timestamp.combine(cand.date(), ts.time())).tz_localize(NY)
                out.append(cand.tz_convert("UTC"))
                break
    return pd.DatetimeIndex(out)
