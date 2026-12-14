"""Quarterly theory (Daye) as mechanical rules, for the "quarter sequence /
ICT enigma" TikTok Praise sent (chronoscrt, 14 Dec 2026). The video gives no
rules, so this is the standard reading of quarterly theory:

* Every cycle splits into four quarters with roles: Q1 accumulation, Q2
  manipulation, Q3 distribution, Q4 the "X" (continuation or reversal).
* Clocks are New York time. The **day** cycle runs from 18:00 to 18:00 and
  its quarters are 6 hours (18-00, 00-06, 06-12, 12-18). Each 6-hour block is
  a **session** cycle with 90-minute quarters. The **week** cycle's quarters
  are Monday to Thursday (Friday is the X day).

Signal, for one cycle: Q1 sets a range [L1, H1]. If Q2 trades above H1 but
not below L1, that was manipulation up, so Q3 should distribute down: short
at the first bar of Q3, stop at Q2's high. The mirror image (Q2 sweeps L1
only) buys with the stop at Q2's low. If Q2 takes both sides or neither,
there's no trade. Exit at the end of Q3 (``exit="q3"``) or Q4 (``"q4"``), or
at ``rr`` x risk if a target is set, whichever is first.

**Alignment** (the "quarter sequence", Q3 + Q3): ``align="q3"`` only trades a
cycle that sits in its parent's Q3 (a session that is 06:00-12:00, a day
that is Wednesday). ``align="q3dir"`` also needs the parent's own Q1/Q2
signal to point the same way.

Fills are on bid/ask: buys at the ask, sells at the bid, the entry at the
open of Q3's first bar, the exit at the last bar's close. A stop hit on a gap
fills at that bar's open. If a bar touches both the stop and the target, the
stop counts. 1R is the distance from the entry bar's mid open to the stop;
R at mid replays the trade on mid prices.

Baselines: ``shift`` moves every clock by that many minutes (are the
official times special?), ``flip`` trades the opposite way (continuation of
the manipulation), and the lab adds random directions at the same moments.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

DAY0 = 18 * 60          # the day cycle starts 18:00 New York
NY = "America/New_York"


def frame(df: pd.DataFrame, minutes: int = 5, shift: int = 0) -> pd.DataFrame:
    """Per-bar cycle ids and quarters. ``df``: close-labelled UTC bars."""
    opent = (df.index - pd.Timedelta(minutes=minutes)).tz_convert(NY)
    t = opent.tz_localize(None)
    mins = ((t - t.normalize()).total_seconds() // 60).astype(int).to_numpy()
    base = t.normalize().to_numpy().astype("datetime64[D]").astype(np.int64)
    m = mins - DAY0 - shift
    day = base + np.floor_divide(m, 1440) + 1          # trading day the bar belongs to (18:00 -> next date)
    m = np.mod(m, 1440)
    out = pd.DataFrame({"day": day, "dq": m // 360, "sq": (m % 360) // 90}, index=df.index)
    out["sid"] = out["day"] * 4 + out["dq"]             # session cycle id
    wd = (day + 3) % 7                                  # 0 = Monday (1970-01-01 was a Thursday)
    out["wd"] = wd
    out["week"] = (day - wd)                            # Monday's day number
    return out


def _cycles(cid: np.ndarray, q: np.ndarray, hi: np.ndarray, lo: np.ndarray) -> pd.DataFrame:
    """One row per cycle: H/L of Q1 and Q2, first/last bar index of Q3 and Q4."""
    d = pd.DataFrame({"cid": cid, "q": q, "hi": hi, "lo": lo, "i": np.arange(len(cid))})
    g = d.groupby(["cid", "q"]).agg(hi=("hi", "max"), lo=("lo", "min"), first=("i", "min"), last=("i", "max"),
                                    n=("i", "size"))
    w = g.unstack("q")
    w = w.reindex(columns=pd.MultiIndex.from_product([["hi", "lo", "first", "last", "n"], range(4)]))
    w.columns = [f"{a}{b + 1}" for a, b in w.columns]
    return w


def signals(cyc: pd.DataFrame, min_bars: int = 2) -> pd.Series:
    """+1 long / -1 short / 0 none from Q2's sweep of Q1."""
    need = ["hi1", "lo1", "hi2", "lo2", "n1", "n2", "first3"]
    ok = cyc[need].notna().all(axis=1) & (cyc["n1"] >= min_bars) & (cyc["n2"] >= min_bars)
    up = cyc["hi2"] > cyc["hi1"]
    dn = cyc["lo2"] < cyc["lo1"]
    s = np.where(up & ~dn, -1, np.where(dn & ~up, 1, 0))
    return pd.Series(np.where(ok, s, 0), index=cyc.index)


def setups(df: pd.DataFrame, level: str, align: str, exit: str, minutes: int = 5, shift: int = 0) -> pd.DataFrame:
    """Candidate trades: entry bar, exit bar, side, stop (before any flip)."""
    f = frame(df, minutes, shift)
    hi, lo = df["high"].to_numpy(float), df["low"].to_numpy(float)
    if level == "day":
        cyc = _cycles(f["day"].to_numpy(), f["dq"].to_numpy(), hi, lo)
        sig = signals(cyc)
        day_wd = f.groupby("day")["wd"].first()
        cyc["parent_q3"] = day_wd.reindex(cyc.index).to_numpy() == 2
        # weekly parent: Monday = Q1, Tuesday = Q2
        wk = pd.DataFrame({"week": f["week"].to_numpy(), "q": f["wd"].to_numpy(), "hi": hi, "lo": lo})
        wk = wk[wk["q"] <= 3]
        wcyc = _cycles(wk["week"].to_numpy(), wk["q"].to_numpy(), wk["hi"].to_numpy(), wk["lo"].to_numpy())
        wcyc["first3"] = 0                                # weeks need Q1, Q2 only
        wsig = signals(wcyc, min_bars=20)
        week_of = f.groupby("day")["week"].first()
        cyc["parent_dir"] = wsig.reindex(week_of.reindex(cyc.index).to_numpy()).fillna(0).to_numpy()
    elif level == "session":
        cyc = _cycles(f["sid"].to_numpy(), f["sq"].to_numpy(), hi, lo)
        sig = signals(cyc)
        cyc["parent_q3"] = (cyc.index.to_numpy() % 4) == 2
        dcyc = _cycles(f["day"].to_numpy(), f["dq"].to_numpy(), hi, lo)
        dsig = signals(dcyc)
        cyc["parent_dir"] = dsig.reindex(cyc.index.to_numpy() // 4).fillna(0).to_numpy()
    else:
        raise ValueError("level must be day or session")
    if align not in ("none", "q3", "q3dir") or exit not in ("q3", "q4"):
        raise ValueError("align none/q3/q3dir, exit q3/q4")
    take = sig != 0
    if align in ("q3", "q3dir"):
        take &= cyc["parent_q3"].to_numpy()
    if align == "q3dir":
        take &= cyc["parent_dir"].to_numpy() == sig.to_numpy()
    c = cyc[take]
    side = sig[take].to_numpy()
    last = c["last4"] if exit == "q4" else c["last3"]
    last = last.fillna(c["last3"])
    out = pd.DataFrame({"entry": c["first3"].astype(int).to_numpy(), "exit": last.astype(int).to_numpy(),
                        "side": side, "stop": np.where(side > 0, c["lo2"], c["hi2"])}, index=c.index)
    return out[out["exit"] >= out["entry"]]


def _one(o, h, l, c, e, x, side, stop, tgt, fill):
    """Exit price of one trade on given price arrays. ``fill`` is the entry price."""
    for j in range(e, x + 1):
        if side > 0:
            if j > e and o[j] <= stop:
                return o[j]
            if l[j] <= stop:
                return stop
            if tgt is not None and h[j] >= tgt:
                return o[j] if (j > e and o[j] >= tgt) else tgt
        else:
            if j > e and o[j] >= stop:
                return o[j]
            if h[j] >= stop:
                return stop
            if tgt is not None and l[j] <= tgt:
                return o[j] if (j > e and o[j] <= tgt) else tgt
    return c[x]


def simulate(df: pd.DataFrame, st: pd.DataFrame, rr: Optional[float] = None, flip: Optional[np.ndarray] = None,
             min_risk: float = 0.0005) -> pd.DataFrame:
    """R per trade after costs (bid/ask) and at mid. ``flip``: per-trade sign multiplier.
    Trades whose stop is closer than ``min_risk`` x price (0.05%) are skipped: Q3 opened
    right at the manipulation extreme, so there's no room for a stop."""
    a = {k: df[k].to_numpy(float) for k in ("open", "high", "low", "close")}
    b = {k: df[f"bid_{k}"].to_numpy(float) for k in ("open", "high", "low", "close")}
    s = {k: df[f"ask_{k}"].to_numpy(float) for k in ("open", "high", "low", "close")}
    rows = []
    sides = st["side"].to_numpy() * (flip if flip is not None else 1)
    for (e, x, side0, stop0), side in zip(st[["entry", "exit", "side", "stop"]].itertuples(index=False), sides):
        ref = a["open"][e]
        risk = (ref - stop0) * side0
        if not np.isfinite(risk) or risk <= min_risk * ref:
            rows.append((np.nan, np.nan, 0))
            continue
        stop = ref - side * risk                       # flipped trades mirror the distance
        tgt = ref + side * rr * risk if rr else None
        mid_exit = _one(a["open"], a["high"], a["low"], a["close"], e, x, side, stop, tgt, ref)
        if side > 0:                                   # long: buy ask, stopped/exited on the bid
            fill = s["open"][e]
            px = _one(b["open"], b["high"], b["low"], b["close"], e, x, side, stop, tgt, fill)
        else:
            fill = b["open"][e]
            px = _one(s["open"], s["high"], s["low"], s["close"], e, x, side, stop, tgt, fill)
        rows.append(((px - fill) * side / risk, (mid_exit - ref) * side / risk, side))
    out = pd.DataFrame(rows, columns=["r_net", "r_mid", "side"], index=df.index[st["entry"].to_numpy()])
    return out
