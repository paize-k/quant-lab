"""The "Powell model" from the leaked "Powell notes" TikTok photo post
(ronin_ce, 15 Dec 2026), as mechanical rules on 5-minute index CFD bars.

The notes are an ICT-style course. Their one concrete model:

1. **Daily bias** (AMD): mark the previous day's high/low and the Asia range.
   If London takes one of those levels and rejects it, New York should trade
   away from it, toward the other side (the draw on liquidity, DOL).
2. **Entry**: in New York, wait for a **rejection block**: a candle whose wick
   sweeps liquidity (here: takes out the New York high so far, for a short)
   and is followed by a **CISD** (change in state of delivery): a close back
   below the open of the up-close candles that made the sweep. Enter on the
   next bar's open, in the bias direction.
3. **Stop** 5-10 points on NQ, or at the swing (the sweep's extreme).
   **Trail the stop** to new highs/lows that get made.
4. Optional: price must be in premium (shorts above the midnight open, longs
   below it), and **SMT**: the partner index (NQ vs ES) must fail to make the
   same new high/low at the sweep.

Clocks are New York time (bar open times): Asia 20:00-00:00, London
02:00-05:00, New York setups from 08:00 (entries 08:30-11:00), flat at 16:00.
One trade a day at most. The notes trade 1-3 minute charts; the data here is
5-minute, which the notes say gives a higher win rate and a lower R:R.

Fills are on bid/ask like ``quarters.simulate``: a buy fills at the ask, a
sell at the bid, a gap through the stop fills at the bar's open, and a bar
that touches both stop and target counts as a stop. The trailing stop moves
to each new 3-bar swing high (short) or swing low (long) made after entry,
once that swing is confirmed by the next bar's close, and only ever tightens.

Baselines (``bias``): ``none`` takes any CISD either way (is London's bias
worth anything?), ``fade`` trades against the bias, and ``random_time``
enters the bias direction at a random New York bar with a stop at the last
hour's extreme (is the CISD trigger worth anything?).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from quant_lab.forex import quarters as Q

NY = Q.NY
ASIA = (20 * 60, 24 * 60)
LONDON = (2 * 60, 5 * 60)
NY_SCAN = 8 * 60                     # NY highs/lows count from 08:00
ENTRY = (8 * 60 + 30, 11 * 60)        # trigger window
FLAT = 16 * 60


def clock(df: pd.DataFrame, minutes: int = 5) -> pd.DataFrame:
    """Trading day (18:00 NY start) and NY minute of each bar's open."""
    f = Q.frame(df, minutes)
    t = (df.index - pd.Timedelta(minutes=minutes)).tz_convert(NY).tz_localize(None)
    f["min"] = ((t - t.normalize()).total_seconds() // 60).astype(int).to_numpy()
    return f[["day", "min"]]


def _cisd_short(o, h, l, c, mins, idx, premium, partner_ok):
    """Scan one day's bars (``idx``) for a bearish sweep + CISD. Returns
    (trigger bar, extreme) or None. Works for longs on negated prices."""
    ny_hi = np.nan
    armed, lvl, ext = False, np.nan, np.nan
    for i in idx:
        if not NY_SCAN <= mins[i] < ENTRY[1]:       # the day starts 18:00, so test the window
            continue
        if np.isfinite(ny_hi) and h[i] > ny_hi:
            k = i if c[i] > o[i] else i - 1
            first = None
            while k >= idx[0] and c[k] > o[k]:
                first = k
                k -= 1
            lvl = o[first] if first is not None else o[i]
            ext = h[i]
            armed = (premium is None or ext > premium) and (partner_ok is None or partner_ok[i])
        ny_hi = h[i] if not np.isfinite(ny_hi) else max(ny_hi, h[i])
        if armed and mins[i] >= ENTRY[0] and c[i] < lvl:
            return i, ext
    return None


def setups(df: pd.DataFrame, stop="swing", pda: bool = False, bias: str = "london",
           partner: Optional[pd.DataFrame] = None, rng: Optional[np.random.Generator] = None,
           minutes: int = 5) -> pd.DataFrame:
    """One row per trade: entry bar, flat bar, side, stop, DOL target.

    ``stop``: "swing" or a fraction of price (0.0006 = 0.06%).
    ``partner``: the other index's bars (same index) for the SMT filter.
    ``bias``: london / none / fade / random_time.
    """
    if bias not in ("london", "none", "fade", "random_time"):
        raise ValueError("bias must be london, none, fade or random_time")
    if bias == "random_time" and rng is None:
        raise ValueError("random_time needs rng")
    f = clock(df, minutes)
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    mins, day = f["min"].to_numpy(), f["day"].to_numpy()
    p_up = p_dn = None
    if partner is not None:
        pr = partner.reindex(df.index)
        ph, pl = pr["high"].to_numpy(float), pr["low"].to_numpy(float)
        # partner fails to make a new NY high (low) on the same bar
        p_up, p_dn = np.zeros(len(df), bool), np.zeros(len(df), bool)
    bounds = np.flatnonzero(np.r_[True, day[1:] != day[:-1], True])
    rows = []
    prev_hl = None
    for a, b in zip(bounds[:-1], bounds[1:]):
        idx = np.arange(a, b)
        m = mins[idx]
        dh, dl = h[idx].max(), l[idx].min()
        pdh_pdl, prev_hl = prev_hl, (dh, dl)
        if pdh_pdl is None:
            continue
        asia = idx[(m >= ASIA[0]) & (m < ASIA[1])]
        lon = idx[(m >= LONDON[0]) & (m < LONDON[1])]
        mid0 = idx[(m >= 0) & (m < LONDON[0])]
        flat = idx[(m < FLAT) & (m >= ENTRY[0])]
        if len(asia) < 6 or len(lon) < 6 or len(mid0) == 0 or len(flat) == 0:
            continue
        up = [pdh_pdl[0], h[asia].max()]
        dn = [pdh_pdl[1], l[asia].min()]
        lh, ll, lc = h[lon].max(), l[lon].min(), c[lon[-1]]
        took_up = any(lh > L and lc < L for L in up)
        took_dn = any(ll < L and lc > L for L in dn)
        lbias = -1 if took_up and not took_dn else 1 if took_dn and not took_up else 0
        x = flat[-1]
        midnight = o[mid0[0]]
        if partner is not None:
            for side, arr in ((-1, p_up), (1, p_dn)):
                ext_p = (ph if side < 0 else -pl)
                ext_s = (h if side < 0 else -l)
                run_p = np.nan
                run_s = np.nan
                for i in idx:
                    if not NY_SCAN <= mins[i] < ENTRY[1]:
                        continue
                    if np.isfinite(run_s) and ext_s[i] > run_s:
                        arr[i] = not (np.isfinite(run_p) and ext_p[i] > run_p)
                    run_s = ext_s[i] if not np.isfinite(run_s) else max(run_s, ext_s[i])
                    if np.isfinite(ext_p[i]):
                        run_p = ext_p[i] if not np.isfinite(run_p) else max(run_p, ext_p[i])
        cands = []
        if bias == "random_time":
            if lbias == 0:
                continue
            win = idx[(m >= ENTRY[0]) & (m < ENTRY[1])]
            if len(win) < 2:
                continue
            i = int(rng.choice(win[:-1]))
            look = np.arange(max(a, i - 11), i + 1)
            ext = h[look].max() if lbias < 0 else l[look].min()
            cands.append((i, lbias, ext))
        else:
            sides = {"london": [lbias], "fade": [-lbias], "none": [-1, 1]}[bias]
            for side in sides:
                if side == 0:
                    continue
                sgn = 1.0 if side < 0 else -1.0
                oo, hh, ll_, cc = (o * sgn, h * sgn, l * sgn, c * sgn) if side < 0 else (-o, -l, -h, -c)
                prem = (midnight * sgn) if pda else None
                ok = (p_up if side < 0 else p_dn) if partner is not None else None
                hit = _cisd_short(oo, hh, ll_, cc, mins, idx, prem, ok)
                if hit is not None:
                    cands.append((hit[0], side, hit[1] * sgn))
        if not cands:
            continue
        i, side, ext = min(cands)
        e = i + 1
        if e > x or e >= b:
            continue
        ref = o[e]
        if stop == "swing":
            st = ext
        else:
            st = ref * (1 + float(stop)) if side < 0 else ref * (1 - float(stop))
        # draw on liquidity: nearest untaken level on the far side, beyond the entry
        if side < 0:
            far = [L for L in dn if ll > L or bias != "london"]
            far = [L for L in far if L < ref]
            tgt = max(far) if far else np.nan
        else:
            far = [L for L in up if lh < L or bias != "london"]
            far = [L for L in far if L > ref]
            tgt = min(far) if far else np.nan
        rows.append((day[a], e, x, side, st, tgt))
    out = pd.DataFrame(rows, columns=["day", "entry", "exit", "side", "stop", "target"])
    return out


def _path(o, h, l, c, e, x, side, stop, tgt, trail, fh, fl):
    """Exit price of one trade on given price arrays; ``fh``/``fl`` are the
    mid highs/lows used to find swings for the trailing stop."""
    for j in range(e, x + 1):
        if trail and j >= e + 2:
            s, k = j - 2, j - 1                       # swing at bar s, confirmed by bar k's close
            if s >= 1:
                if side < 0 and fh[s] > fh[s - 1] and fh[s] > fh[k] and fh[s] < stop:
                    stop = fh[s]
                if side > 0 and fl[s] < fl[s - 1] and fl[s] < fl[k] and fl[s] > stop:
                    stop = fl[s]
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


def simulate(df: pd.DataFrame, st: pd.DataFrame, exit: str = "trail", flip: Optional[np.ndarray] = None,
             min_risk: float = 0.0002) -> pd.DataFrame:
    """R per trade after costs (bid/ask) and at mid.

    ``exit``: trail (trailing stop, flat 16:00), dol (target = draw on
    liquidity), dol_trail (both), rr2 (2R target). Trades with no DOL are
    skipped for the dol exits. Stops closer than ``min_risk`` (0.02%) are
    skipped."""
    if exit not in ("trail", "dol", "dol_trail", "rr2"):
        raise ValueError("exit must be trail, dol, dol_trail or rr2")
    a = {k: df[k].to_numpy(float) for k in ("open", "high", "low", "close")}
    bid = {k: df[f"bid_{k}"].to_numpy(float) for k in ("open", "high", "low", "close")}
    ask = {k: df[f"ask_{k}"].to_numpy(float) for k in ("open", "high", "low", "close")}
    trail = exit in ("trail", "dol_trail")
    rows, when = [], []
    sides = st["side"].to_numpy() * (flip if flip is not None else 1)
    for (e, x, side0, stop0, tgt0), side in zip(st[["entry", "exit", "side", "stop", "target"]].itertuples(index=False),
                                                 sides):
        ref = a["open"][e]
        risk = (ref - stop0) * side0
        if not np.isfinite(risk) or risk <= min_risk * ref:
            continue
        if exit in ("dol", "dol_trail"):
            if not np.isfinite(tgt0):
                continue
            tgt = ref + side * abs(tgt0 - ref)        # a flipped trade mirrors the distance
        elif exit == "rr2":
            tgt = ref + side * 2 * risk
        else:
            tgt = None
        stop = ref - side * risk
        mid = _path(a["open"], a["high"], a["low"], a["close"], e, x, side, stop, tgt, trail, a["high"], a["low"])
        if side > 0:
            fill = ask["open"][e]
            px = _path(bid["open"], bid["high"], bid["low"], bid["close"], e, x, side, stop, tgt, trail,
                       a["high"], a["low"])
        else:
            fill = bid["open"][e]
            px = _path(ask["open"], ask["high"], ask["low"], ask["close"], e, x, side, stop, tgt, trail,
                       a["high"], a["low"])
        rows.append(((px - fill) * side / risk, (mid - ref) * side / risk, side))
        when.append(df.index[e])
    return pd.DataFrame(rows, columns=["r_net", "r_mid", "side"], index=pd.DatetimeIndex(when))
