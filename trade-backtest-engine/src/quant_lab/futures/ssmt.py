"""Sequential SMT ("SSMT"): divergence between two index futures across
consecutive quarters of a time cycle.

The idea (ICT "quarterly theory", as taught by @apollommxm): split a cycle
(a day, a 6-hour session, or 90 minutes) into four equal quarters. Compare
each quarter only with the one just before it. If, during quarter q, NQ takes
out the low of quarter q-1 but ES doesn't (or the other way round), the
sell-off is "not confirmed" and the trader buys the reversal. The mirror image
at the highs is a sell.

Everything here works on two aligned 1-minute markets and is causal: a signal
at bar t uses bars up to and including t, and the trade enters at the open of
bar t+1.

Cycles, in New York wall-clock time (the trading day starts at 18:00):

* ``day``:     18:00 to 18:00, quarters of 6 hours (Asia, London, NY AM, NY PM)
* ``session``: 6 hours, quarters of 90 minutes (e.g. NY AM: 06:00, 07:30,
  09:00, 10:30)
* ``90m``:     90 minutes, quarters of 22.5 minutes (e.g. 09:00, 09:22:30,
  09:45, 10:07:30)
* ``news``:    07:00-08:30 only, quarters of 22.5 minutes: the 90 minutes
  before the 08:30 US releases (CPI, jobs). Trades may run to 09:30.

Time is kept as ``wall``: whole minutes since 1970-01-01 00:00 of New York
wall-clock time, minus 18 hours, so every cycle starts on a multiple of its
length.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

NY = "America/New_York"
SHIFT_MIN = 18 * 60          # cycles start at 18:00 New York
NEWS_START, NEWS_END, NEWS_EXIT = 13 * 60, 14 * 60 + 30, 15 * 60 + 30   # 07:00, 08:30, 09:30 after the shift
HTF = {"90m": "session", "session": "day", "day": "week", "news": "day"}
CYCLES = ("day", "session", "90m")


@dataclass
class Market:
    name: str
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray   # noqa: E741
    c: np.ndarray
    cost: float      # round trip in index points (spread + fees)


@dataclass
class Pair:
    utc: pd.DatetimeIndex      # bar open times, UTC
    wall: np.ndarray           # int64 minutes, NY wall clock - 18h
    m: List[Market]            # two markets, same length
    atr: np.ndarray            # (2, n) average daily range of the 14 previous days, per bar

    @property
    def n(self) -> int:
        return len(self.wall)

    def trading_date(self, bar: np.ndarray) -> np.ndarray:
        """CME trading date of each bar (the session that opened at 18:00 the evening before)."""
        return (pd.Timestamp("1970-01-01") + pd.to_timedelta(self.wall[bar] // 1440 + 1, unit="D")).values


def wall_minutes(utc: pd.DatetimeIndex) -> np.ndarray:
    ny = utc.tz_convert(NY).tz_localize(None)
    w = ny.values.astype("datetime64[m]").astype(np.int64) - SHIFT_MIN
    return np.maximum.accumulate(w)   # DST fall-back repeats an hour; CME is shut then, but stay monotone


def daily_atr(wall: np.ndarray, h: np.ndarray, l: np.ndarray, days: int = 14) -> np.ndarray:  # noqa: E741
    """Average high-low range of the previous ``days`` trading days, for every bar."""
    day = wall // 1440
    s = pd.DataFrame({"d": day, "h": h, "l": l}).groupby("d").agg(h=("h", "max"), l=("l", "min"))
    rng = (s["h"] - s["l"]).rolling(days, min_periods=5).mean().shift(1)
    return rng.reindex(day).to_numpy()


def make_pair(a: pd.DataFrame, b: pd.DataFrame, names: Sequence[str], costs: Sequence[float]) -> Pair:
    """Align two 1-minute frames (UTC open-labelled index) on their common bars."""
    idx = a.index.intersection(b.index).sort_values()
    if idx.tz is None:
        idx = idx.tz_localize("UTC")
        a, b = a.tz_localize("UTC") if a.index.tz is None else a, b.tz_localize("UTC") if b.index.tz is None else b
    wall = wall_minutes(idx)
    ms, atr = [], []
    for df, name, cost in zip((a, b), names, costs):
        d = df.loc[idx]
        o, h, l, c = (d[f].to_numpy(float, copy=True) for f in ("open", "high", "low", "close"))  # noqa: E741
        ms.append(Market(name, o, h, l, c, float(cost)))
        atr.append(daily_atr(wall, h, l))
    return Pair(idx, wall, ms, np.vstack(atr))


# ----------------------------------------------------------------- cycles
@dataclass
class Quarters:
    key: np.ndarray      # per bar: cycle * 4 + quarter, or -1 outside the cycle's window
    q: np.ndarray        # per bar: quarter 0..3 (-1 outside)
    end: np.ndarray      # per bar: wall minute the cycle ends (trades exit by then)
    hold: float          # minutes a trade may last (one quarter)
    qlen: float          # minutes in a quarter


def quarters(wall: np.ndarray, cycle: str) -> Quarters:
    if cycle == "day":
        clen, qlen = 1440, 360.0
    elif cycle == "session":
        clen, qlen = 360, 90.0
    elif cycle == "90m":
        clen, qlen = 90, 22.5
    elif cycle == "news":
        cyc, pos = wall // 1440, wall % 1440
        inside = (pos >= NEWS_START) & (pos < NEWS_END)
        q = np.where(inside, ((pos - NEWS_START) * 2) // 45, -1)
        key = np.where(inside, cyc * 4 + q, -1)
        return Quarters(key, q, cyc * 1440 + NEWS_EXIT, np.inf, 22.5)
    else:
        raise ValueError(cycle)
    cyc, pos = wall // clen, wall % clen
    q = ((pos * 2) // int(qlen * 2)).astype(np.int64)
    return Quarters(cyc * 4 + q, q, (cyc + 1) * clen, qlen, qlen)


def _runs(key: np.ndarray):
    """Start/end (exclusive) of every run of equal non-negative keys."""
    n = len(key)
    brk = np.flatnonzero(np.diff(key) != 0) + 1
    starts = np.concatenate([[0], brk])
    ends = np.concatenate([brk, [n]])
    keep = key[starts] >= 0
    return starts[keep], ends[keep]


def _first_true(flag: np.ndarray, gid: np.ndarray, n_groups: int) -> np.ndarray:
    """Index of the first True bar in each group (-1 if none)."""
    out = np.full(n_groups, -1, dtype=np.int64)
    idx = np.flatnonzero(flag)
    if len(idx):
        g, first = np.unique(gid[idx], return_index=True)
        out[g] = idx[first]
    return out


# ----------------------------------------------------------------- events
EVENT_COLS = ["g", "k", "d", "sig", "smt", "q"]


@dataclass
class Events:
    """Every first sweep of the reference quarter, per market and side."""
    table: pd.DataFrame          # columns EVENT_COLS
    qs: Quarters
    g_start: np.ndarray
    g_end: np.ndarray
    ref_low: np.ndarray          # (2, n_groups)
    ref_high: np.ndarray
    run_low: np.ndarray          # (2, n) running low of each bar's quarter so far
    run_high: np.ndarray


def sweep_events(pair: Pair, cycle: str, lag: int = 1, entry: str = "now", min_cover: float = 0.5) -> Events:
    """Find, in each quarter q, the first bar where each market breaks the low
    (or high) of quarter q - ``lag`` of the same cycle.

    ``entry="now"`` signals on that bar. ``entry="confirm"`` waits for the
    sweeping market to close back inside the reference range (above the low
    for a buy) within the same quarter.

    ``smt`` is True when the *other* market had not broken its own reference
    level by the signal bar: that is the divergence.
    """
    qs = quarters(pair.wall, cycle)
    gs, ge = _runs(qs.key)
    ng = len(gs)
    gkey, gq = qs.key[gs], qs.q[gs]
    # reference group: same cycle, quarter q - lag
    pos = np.searchsorted(gkey, gkey - lag)
    pos_c = np.clip(pos, 0, ng - 1)
    has_ref = (gq >= lag) & (pos < ng) & (gkey[pos_c] == gkey - lag)
    cover = ge[pos_c] - gs[pos_c]
    has_ref &= cover >= min_cover * qs.qlen
    ref = np.where(has_ref, pos_c, -1)

    gid = np.full(pair.n, -1, dtype=np.int64)
    for j in range(ng):              # cheap: one slice assignment per quarter
        gid[gs[j]:ge[j]] = j
    inside = gid >= 0
    gidx = np.where(inside, gid, 0)

    ref_low = np.full((2, ng), np.nan)
    ref_high = np.full((2, ng), np.nan)
    run_low = np.full((2, pair.n), np.nan)
    run_high = np.full((2, pair.n), np.nan)
    for k, m in enumerate(pair.m):
        lo = np.array([m.l[a:b].min() for a, b in zip(gs, ge)])
        hi = np.array([m.h[a:b].max() for a, b in zip(gs, ge)])
        ref_low[k, has_ref] = lo[ref[has_ref]]
        ref_high[k, has_ref] = hi[ref[has_ref]]
        s = pd.Series(np.where(inside, m.l, np.nan))
        run_low[k] = s.groupby(gid).cummin().to_numpy()
        s = pd.Series(np.where(inside, m.h, np.nan))
        run_high[k] = s.groupby(gid).cummax().to_numpy()

    first = {}
    for k in range(2):
        for d in (1, -1):
            if d == 1:
                level = ref_low[k][gidx]
                brk = inside & (run_low[k] < level)
            else:
                level = ref_high[k][gidx]
                brk = inside & (run_high[k] > level)
            f = _first_true(brk, gid, ng)
            if entry == "confirm":
                after = inside & (np.arange(pair.n) >= np.where(f >= 0, f, pair.n)[gidx])
                back = (pair.m[k].c > level) if d == 1 else (pair.m[k].c < level)
                sig = _first_true(after & back, gid, ng)
                sig = np.where(f >= 0, sig, -1)
            elif entry == "now":
                sig = f
            else:
                raise ValueError(entry)
            first[(k, d)] = (f, sig)

    rows = []
    for k in range(2):
        for d in (1, -1):
            f_other = first[(1 - k, d)][0]
            sig = first[(k, d)][1]
            ok = sig >= 0
            j = np.flatnonzero(ok)
            smt = (f_other[j] < 0) | (f_other[j] > sig[j])
            rows.append(pd.DataFrame({"g": j, "k": k, "d": d, "sig": sig[j], "smt": smt, "q": gq[j]}))
    table = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=EVENT_COLS)
    return Events(table, qs, gs, ge, ref_low, ref_high, run_low, run_high)


def pick(ev: Events, which: str = "smt") -> pd.DataFrame:
    """One signal per quarter: the earliest. ``which``: "smt" (divergence only),
    "nosmt" (sweeps where the other market also swept: no divergence), "all"."""
    t = ev.table
    if which == "smt":
        t = t[t.smt]
    elif which == "nosmt":
        t = t[~t.smt]
    elif which != "all":
        raise ValueError(which)
    if t.empty:
        return t
    t = t.sort_values(["g", "sig", "k"])
    first_sig = t.groupby("g")["sig"].transform("min")
    t = t[t.sig == first_sig]
    # a buy and a sell on the same bar is ambiguous: skip the quarter
    both = t.groupby("g")["d"].transform("nunique") > 1
    t = t[~both]
    return t.drop_duplicates("g", keep="first").reset_index(drop=True)


# ----------------------------------------------------------------- trades
@dataclass
class Trades:
    k: np.ndarray        # traded market
    e: np.ndarray        # entry bar
    d: np.ndarray        # +1 buy, -1 sell
    entry: np.ndarray
    stop: np.ndarray
    target: np.ndarray
    cap: np.ndarray      # last bar the trade may be open
    q: np.ndarray        # quarter of the signal
    g: np.ndarray        # quarter group of the signal

    def __len__(self) -> int:
        return len(self.e)

    def subset(self, mask: np.ndarray) -> "Trades":
        return Trades(*(getattr(self, f)[mask] for f in ("k", "e", "d", "entry", "stop", "target", "cap", "q", "g")))

    @property
    def risk(self) -> np.ndarray:
        return self.d * (self.entry - self.stop)


def cap_bar(pair: Pair, e: np.ndarray, until_wall: np.ndarray) -> np.ndarray:
    """Last bar before ``until_wall`` (minutes)."""
    return np.searchsorted(pair.wall, until_wall, side="left") - 1


def htf_bias(pair: Pair, cycle: str, k: np.ndarray, bar: np.ndarray) -> np.ndarray:
    """Direction of the previous higher-timeframe cycle (close vs open) for the
    traded market, known at ``bar``: +1 up, -1 down, 0 unknown or flat."""
    w = pair.wall
    kind = HTF[cycle]
    if kind == "week":
        cyc = (w // 1440 - 3) // 7         # weeks starting Sunday 18:00 New York
    elif kind == "day":
        cyc = w // 1440
    else:
        cyc = w // 360
    starts = np.concatenate([[0], np.flatnonzero(np.diff(cyc) != 0) + 1])
    ends = np.concatenate([starts[1:], [len(w)]])
    out = np.zeros(len(bar), dtype=np.int64)
    run = np.searchsorted(starts, bar, side="right") - 1          # the bar's own HTF cycle
    prev = run - 1
    ok = prev >= 0
    for kk in (0, 1):
        m = pair.m[kk]
        sel = ok & (k == kk)
        p = prev[sel]
        out[sel] = np.sign(m.c[ends[p] - 1] - m.o[starts[p]]).astype(np.int64)
    return out


def build_trades(pair: Pair, ev: Events, picked: pd.DataFrame, trade: str = "swept", target: str = "rr2",
                 bias: str = "none", cycle: str = "day", buf_atr: float = 0.1, rr: float = 2.0,
                 min_reward: float = 0.5) -> Trades:
    """Turn signals into orders.

    * traded market: the one that swept (``trade="swept"``) or the one that held
      (``"held"``).
    * entry: open of the bar after the signal.
    * stop (buy): below the lower of the traded market's reference low and its
      low so far this quarter, by ``buf_atr`` x its daily ATR. For the market
      that swept that is the sweep's low; for the one that held, the level it
      held. Sells mirror this.
    * target: ``rr`` x risk (``"rr2"``), or the other side of the reference
      quarter's range (``"range"``); a range target worth less than
      ``min_reward`` R skips the trade.
    * exit at the target, the stop, after one quarter, or at the cycle's end.
    """
    empty = Trades(*(np.array([], dtype=t) for t in (np.int64, np.int64, np.int64, float, float, float,
                                                       np.int64, np.int64, np.int64)))
    if picked.empty:
        return empty
    g = picked.g.to_numpy(np.int64)
    sig = picked.sig.to_numpy(np.int64)
    d = picked.d.to_numpy(np.int64)
    k = picked.k.to_numpy(np.int64)
    if trade == "held":
        k = 1 - k
    elif trade != "swept":
        raise ValueError(trade)
    e = sig + 1
    ok = e < pair.n
    e = np.minimum(e, pair.n - 1)
    ok &= (pair.wall[e] - pair.wall[sig]) <= 5            # no entry across a halt
    o = np.vstack([m.o for m in pair.m])
    entry = o[k, e]
    ref_lo, ref_hi = ev.ref_low[k, g], ev.ref_high[k, g]
    run_lo, run_hi = ev.run_low[k, sig], ev.run_high[k, sig]
    atr = pair.atr[k, e]
    ok &= np.isfinite(atr)
    buf = buf_atr * np.nan_to_num(atr)
    stop = np.where(d == 1, np.fmin(ref_lo, run_lo) - buf, np.fmax(ref_hi, run_hi) + buf)
    risk = d * (entry - stop)
    ok &= risk > 0
    if target == "rr2":
        tgt = entry + d * rr * risk
    elif target == "range":
        tgt = np.where(d == 1, ref_hi, ref_lo)
        ok &= d * (tgt - entry) >= min_reward * np.where(risk > 0, risk, np.inf)
    else:
        raise ValueError(target)
    until = np.minimum(pair.wall[e] + ev.qs.hold, ev.qs.end[sig])
    cap = cap_bar(pair, e, until)
    ok &= cap >= e
    if bias != "none":
        b = htf_bias(pair, cycle, k, sig)
        ok &= b == d
    q = picked.q.to_numpy(np.int64)
    return Trades(k[ok], e[ok], d[ok], entry[ok], stop[ok], tgt[ok], cap[ok], q[ok], g[ok])


def simulate(pair: Pair, t: Trades) -> np.ndarray:
    """R multiple at mid for each trade. The stop is checked before the target
    on every bar, including the entry bar (pessimistic). A gap through either
    level fills at the bar's open."""
    out = np.empty(len(t))
    H = [m.h for m in pair.m]
    L = [m.l for m in pair.m]
    O = [m.o for m in pair.m]
    C = [m.c for m in pair.m]
    for i in range(len(t)):
        k, e, cap, d = t.k[i], t.e[i], t.cap[i], t.d[i]
        stop, tgt, entry = t.stop[i], t.target[i], t.entry[i]
        h, l = H[k][e:cap + 1], L[k][e:cap + 1]  # noqa: E741
        if d == 1:
            hs, ht = l <= stop, h >= tgt
        else:
            hs, ht = h >= stop, l <= tgt
        js = int(np.argmax(hs)) if hs.any() else 1 << 30
        jt = int(np.argmax(ht)) if ht.any() else 1 << 30
        if js == jt == 1 << 30:
            px = C[k][cap]
        elif js <= jt:
            op = O[k][e + js]
            px = op if (js > 0 and d * (op - stop) < 0) else stop
        else:
            op = O[k][e + jt]
            px = op if (jt > 0 and d * (op - tgt) > 0) else tgt
        out[i] = d * (px - entry)
    return out / t.risk


def cost_r(pair: Pair, t: Trades) -> np.ndarray:
    costs = np.array([m.cost for m in pair.m])
    return costs[t.k] / t.risk


# ---------------------------------------------------------------- baselines
def random_times(pair: Pair, ev: Events, t: Trades, rng: np.random.Generator) -> Trades:
    """Same direction, market and quarter number (e.g. "the third quarter"),
    but the entry minute is drawn at random from a random cycle's quarter, so
    it knows nothing about the path that produced the real signal. Stop and
    target distances are copied in units of daily ATR, so they scale with the
    price level of the year they land in.

    (Drawing the minute from the signal's *own* quarter would leak the future:
    a buy taken before the sweep "knows" price is about to fall to the low.)
    """
    gq = ev.qs.q[ev.g_start]
    pool = {qq: np.flatnonzero(gq == qq) for qq in np.unique(t.q)}
    g = np.empty(len(t), dtype=np.int64)
    for qq, groups in pool.items():
        sel = t.q == qq
        g[sel] = groups[rng.integers(0, len(groups), size=int(sel.sum()))]
    gs, ge = ev.g_start[g], ev.g_end[g]
    sig = gs + (rng.random(len(t)) * (ge - gs)).astype(np.int64)
    e = np.minimum(sig + 1, pair.n - 1)
    o = np.vstack([m.o for m in pair.m])
    entry = o[t.k, e]
    atr0, atr1 = pair.atr[t.k, t.e], pair.atr[t.k, e]
    scale = atr1 / atr0
    risk, reward = t.risk * scale, t.d * (t.target - t.entry) * scale
    until = np.minimum(pair.wall[e] + ev.qs.hold, ev.qs.end[sig])
    cap = cap_bar(pair, e, until)
    ok = (cap >= e) & ((pair.wall[e] - pair.wall[sig]) <= 5) & np.isfinite(scale) & (risk > 0)
    r = Trades(t.k, e, t.d, entry, entry - t.d * risk, entry + t.d * reward, cap, t.q, g)
    return r.subset(ok)


def redirect(t: Trades, d: np.ndarray) -> Trades:
    """Same entries and distances, new directions (coin flip or reversed)."""
    risk, reward = t.risk, t.d * (t.target - t.entry)
    return Trades(t.k, t.e, d, t.entry, t.entry - d * risk, t.entry + d * reward, t.cap, t.q, t.g)


def daily_returns(pair: Pair, t: Trades, r_net: np.ndarray, risk_frac: float,
                  index: Optional[pd.DatetimeIndex] = None) -> pd.Series:
    """Account return per trading day, risking ``risk_frac`` of equity a trade."""
    days = pd.DatetimeIndex(pair.trading_date(t.e)) if len(t) else pd.DatetimeIndex([])
    s = pd.Series(r_net * risk_frac, index=days).groupby(level=0).sum()
    if index is not None:
        s = s.reindex(index, fill_value=0.0)
    return s


def summary(r_mid: np.ndarray, r_net: np.ndarray, years: float) -> Dict[str, float]:
    n = len(r_mid)
    if n == 0:
        return {"n": 0, "per_year": 0.0, "r_mid": np.nan, "r_net": np.nan, "win": np.nan, "t": np.nan}
    sd = r_net.std(ddof=1) if n > 1 else np.nan
    return {"n": n, "per_year": n / years, "r_mid": float(r_mid.mean()), "r_net": float(r_net.mean()),
            "win": float((r_mid > 0).mean()), "t": float(r_net.mean() / sd * np.sqrt(n)) if sd and sd > 0 else np.nan}
