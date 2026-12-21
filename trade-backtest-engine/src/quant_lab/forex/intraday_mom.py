"""Market intraday momentum and the overnight-gap fade, on index CFD
5-minute bars, from the research shortlist (21 Dec 2026).

**Intraday momentum** (Gao, Han, Li & Zhou 2018, *JFE*; Baltussen, Da,
Lammers & Martens 2021, *JFE*). The return from the previous cash close to
the end of the first ``first`` minutes of today's cash session predicts the
return of the last ``last`` minutes, in the same direction. The papers also
use the second-to-last half hour as a predictor. ``signal``:

* ``first``: sign of r_first (previous close -> open + ``first`` minutes)
* ``penult``: sign of the half hour before the last window
* ``both``: trade only when the two agree
* ``sum``: sign of r_first + r_penult

Enter at the open of the last window (ask to buy, bid to sell) and exit at
the cash close. ``min_abs``: skip days whose |r_first| is below that
fraction of its trailing 60-day median (the papers find the effect is
stronger on big-move days).

**Overnight-gap fade** (after Lou, Polk & Skouras 2019, *JFE*): the gap from
the previous cash close to the cash open partly reverses during the day.
Enter against the gap at the open + ``delay`` minutes and exit after ``hold``
minutes or at the cash close.

Sessions are each market's cash hours, in its own time zone (bar open
times): US indices 09:30-16:00 New York, the DAX 09:00-17:30 Frankfurt.
Returns are basis points of price, 1x notional.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd

SESSIONS: Dict[str, Tuple[str, int, int]] = {
    "NAS100_USD": ("America/New_York", 9 * 60 + 30, 16 * 60),
    "SPX500_USD": ("America/New_York", 9 * 60 + 30, 16 * 60),
    "US30_USD": ("America/New_York", 9 * 60 + 30, 16 * 60),
    "DE30_EUR": ("Europe/Berlin", 9 * 60, 17 * 60 + 30),
}


def daily_points(df: pd.DataFrame, inst: str, marks, minutes: int = 5) -> pd.DataFrame:
    """For each local trading day, the bar *closing* at each mark (minutes after
    local midnight): mid close, and bid/ask open of the bar *starting* there.
    Columns: c<m>, o<m>, bo<m>, ao<m>. Missing bars give NaN."""
    tz = SESSIONS[inst][0]
    close_t = df.index.tz_convert(tz)
    open_t = (df.index - pd.Timedelta(minutes=minutes)).tz_convert(tz)
    cm = (close_t.hour * 60 + close_t.minute).to_numpy()
    om = (open_t.hour * 60 + open_t.minute).to_numpy()
    cday = close_t.tz_localize(None).normalize()
    oday = open_t.tz_localize(None).normalize()
    out = {}
    for m in marks:
        sel = cm == m
        out[f"c{m}"] = pd.Series(df["close"].to_numpy()[sel], index=cday[sel])
        sel = om == m
        out[f"o{m}"] = pd.Series(df["open"].to_numpy()[sel], index=oday[sel])
        out[f"bo{m}"] = pd.Series(df["bid_open"].to_numpy()[sel], index=oday[sel])
        out[f"ao{m}"] = pd.Series(df["ask_open"].to_numpy()[sel], index=oday[sel])
        sel = cm == m
        out[f"bc{m}"] = pd.Series(df["bid_close"].to_numpy()[sel], index=cday[sel])
        out[f"ac{m}"] = pd.Series(df["ask_close"].to_numpy()[sel], index=cday[sel])
    d = pd.DataFrame({k: v[~v.index.duplicated(keep="last")] for k, v in out.items()})
    d = d[d.index.dayofweek < 5]
    return d


def _fills(d, entry_m, exit_m, side):
    fill = np.where(side > 0, d[f"ao{entry_m}"], d[f"bo{entry_m}"])
    px = np.where(side > 0, d[f"bc{exit_m}"], d[f"ac{exit_m}"])
    mid_in, mid_out = d[f"o{entry_m}"].to_numpy(), d[f"c{exit_m}"].to_numpy()
    return ((px - fill) / mid_in * 1e4 * side, (mid_out - mid_in) / mid_in * 1e4 * side)


def momentum(df: pd.DataFrame, inst: str, first: int = 30, last: int = 30, signal: str = "first",
             min_abs: float = 0.0, mode: str = "follow", rng=None) -> pd.DataFrame:
    """bps per day for the last-window trade. ``mode``: follow, fade, long, coin."""
    if signal not in ("first", "penult", "both", "sum"):
        raise ValueError("signal must be first, penult, both or sum")
    _, o, c = SESSIONS[inst]
    m_first, m_entry = o + first, c - last
    m_pen = m_entry - 30
    d = daily_points(df, inst, sorted({c, m_first, m_entry, m_pen}))
    prev_close = d[f"c{c}"].shift(1)
    r_first = (d[f"c{m_first}"] - prev_close) / prev_close
    r_pen = (d[f"c{m_entry}"] - d[f"c{m_pen}"]) / d[f"c{m_pen}"]
    s1, s2 = np.sign(r_first), np.sign(r_pen)
    side = {"first": s1, "penult": s2, "both": np.where(s1 == s2, s1, 0), "sum": np.sign(r_first + r_pen)}[signal]
    side = pd.Series(np.asarray(side, float), index=d.index)
    if min_abs > 0:
        med = r_first.abs().rolling(60, min_periods=20).median().shift(1)
        side[(r_first.abs() < min_abs * med) | med.isna()] = 0
    if mode == "fade":
        side = -side
    elif mode == "long":
        side = side.abs()
    elif mode == "coin":
        side = side.abs() * rng.choice([-1.0, 1.0], size=len(side))
    net, mid = _fills(d, m_entry, c, side.to_numpy())
    out = pd.DataFrame({"bps_net": net, "bps_mid": mid, "side": side.to_numpy()}, index=d.index)
    return out[(out["side"] != 0) & np.isfinite(out["bps_net"]) & np.isfinite(out["bps_mid"])]


def gap_fade(df: pd.DataFrame, inst: str, delay: int = 5, hold: int = 60, min_abs: float = 0.0,
             mode: str = "fade", rng=None) -> pd.DataFrame:
    """Trade against (``fade``) or with (``follow``) the overnight gap."""
    _, o, c = SESSIONS[inst]
    m_entry = o + delay
    m_exit = min(m_entry + hold, c)
    d = daily_points(df, inst, sorted({o, c, m_entry, m_exit}))
    prev_close = d[f"c{c}"].shift(1)
    gap = (d[f"c{o}"] - prev_close) / prev_close            # close of the bar ending at the open = the opening print
    side = -np.sign(gap)
    if min_abs > 0:
        med = gap.abs().rolling(60, min_periods=20).median().shift(1)
        side[(gap.abs() < min_abs * med) | med.isna()] = 0
    side = pd.Series(np.asarray(side, float), index=d.index)
    if mode == "follow":
        side = -side
    elif mode == "long":
        side = side.abs()
    elif mode == "coin":
        side = side.abs() * rng.choice([-1.0, 1.0], size=len(side))
    net, mid = _fills(d, m_entry, m_exit, side.to_numpy())
    out = pd.DataFrame({"bps_net": net, "bps_mid": mid, "side": side.to_numpy()}, index=d.index)
    return out[(out["side"] != 0) & np.isfinite(out["bps_net"]) & np.isfinite(out["bps_mid"])]
