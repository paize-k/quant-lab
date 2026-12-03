"""The "ledge" model, turned into rules a computer can test.

The source is a TikTok write-up ("wicked's trading model"): mark low volume
nodes (ledges) on a 6PM-6PM session volume profile, keep the clean ones, get
a bias from the 30-minute TPO and overnight single prints, and take
"aggressive ledge trades" around the 9:30 New York open, ideally with a
single print + SMT + LVN lining up. Every discretionary step below has been
given a number; the theory chapter lists each choice and why.

Day ``D`` timeline (New York time)::

    D-1 18:00 ............ D 09:30 ......... D 16:00 .. 17:00
    |<---- overnight (ON) ---->|<---- RTH ---->|
    levels, bias and targets are frozen at 09:30 from:
      * full-session profiles of D-1 .. D-k and the ON profile of D
      * the 30-minute TPO of D-1's RTH (or of the ON session)
      * D-1 RTH single prints, kept if ON trading did not fill them

Rules (``LedgeParams`` holds every number):

1. **Levels.** LVNs of each profile (``find_lvns``). With ``align`` a level
   is kept only if an LVN from a *different* profile sits within
   ``align_tol_bins`` bins. A level is deleted once ``consol_bars`` 1-minute
   bars have traded through it since its profile closed ("consolidated
   through"); this keeps counting live during the session.
2. **Bias.** TPO upper-half share >= 0.5 + ``bias_thr`` -> long only;
   <= 0.5 - ``bias_thr`` -> short only; otherwise no trade. With
   ``sp_mode="confirm"``, the net vote of respected single prints (below
   price = bullish, above = bearish) must not point the other way.
3. **Entry.** From ``window_start`` (09:30) to ``window_end``: long when price comes *down*
   into a level below it (short: up into a level above). Without SMT a
   resting limit at the level fills only if price trades ``through_ticks``
   beyond it. With SMT (``ismt``/``smt``) we wait up to ``smt_wait`` bars
   after the touch for a divergence vs the partner market in our direction
   and enter at that bar's close (market order, 1 tick slippage), as long
   as the risk to the stop is between 0.5x and 2x the planned stop.
4. **Skip if it pushes into a POC.** With ``avoid_poc`` a long is skipped
   when any profile's POC is above the level but closer than
   ``poc_room_r`` x risk (short: mirror).
5. **Exits.** Stop ``stop_bps`` beyond the level. Target: the nearest
   respected single print in the trade's direction if ``use_sp_target`` and
   it is at least 1R away, else ``target_r`` x risk. Time stop after
   ``max_hold`` minutes or at 15:55. If stop and target are both inside one
   bar we assume the stop hit first.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from quant_lab.futures.volume_profile.profile import NY, Profile, build_profile, find_lvns, session_dates
from quant_lab.futures.volume_profile.smt import ismt, smt
from quant_lab.futures.volume_profile.tpo import TPOProfile, build_tpo, single_print_zones

RTH_OPEN = 9 * 60 + 30
RTH_CLOSE = 16 * 60
LAST_EXIT = 15 * 60 + 55


@dataclass(frozen=True)
class LedgeParams:
    lookback_sessions: int = 2        # full-session profiles D-1..D-k (plus the ON profile)
    align: bool = True
    align_tol_bins: int = 4
    avoid_poc: bool = True
    poc_room_r: float = 1.0
    consol_bars: int = 30             # 0 = never delete levels
    tpo_source: str = "prior_rth"     # or "overnight"
    bias_thr: float = 0.05
    sp_mode: str = "confirm"          # or "ignore"
    smt_mode: str = "ismt"            # "off", "ismt" or "smt"
    smt_wait: int = 5
    stop_bps: float = 6.0
    target_r: float = 2.0
    use_sp_target: bool = True
    window_start: int = RTH_OPEN      # minutes after midnight NY
    window_end: int = 10 * 60 + 30
    max_hold: int = 90
    max_trades: int = 2
    through_ticks: int = 1

    def label(self) -> str:
        return (f"lb{self.lookback_sessions} al{int(self.align)} poc{int(self.avoid_poc)} "
                f"cb{self.consol_bars} {self.tpo_source[:3]} th{self.bias_thr:g} sp:{self.sp_mode[:3]} "
                f"smt:{self.smt_mode} st{self.stop_bps:g} tr{self.target_r:g} "
                f"{self.window_start // 60}:{self.window_start % 60:02d}-{self.window_end // 60}:{self.window_end % 60:02d}")


@dataclass
class DayContext:
    day: date
    # Today's session bars (traded market A and partner B), from 09:00 so SMT
    # has some history; ``i0`` is the first 09:30 bar.
    minutes: np.ndarray
    o: np.ndarray
    h: np.ndarray
    l: np.ndarray
    c: np.ndarray
    hb: np.ndarray
    lb: np.ndarray
    i0: int
    price_0930: float
    # levels: (price, source index, bars through it before 09:30)
    lvns: Dict[int, List[float]]       # source k (1 = D-1, ..., 0 = ON) -> LVN prices
    pre_counts: Dict[int, np.ndarray]  # same shape as lvns[k]
    pocs: List[float]
    tpo_upper: Dict[str, float]        # "prior_rth" / "overnight" -> upper share
    sp_zones: List[tuple]              # respected single prints (lo, hi)
    bin_size: float
    ts: Optional[pd.DatetimeIndex] = None


@dataclass
class Trade:
    day: date
    side: int
    entry_ts: pd.Timestamp
    entry: float
    stop: float
    target: float
    exit_ts: pd.Timestamp
    exit: float
    reason: str
    level: float
    pnl_usd: float
    r: float


def _through_counts(levels: Sequence[float], h: np.ndarray, l: np.ndarray) -> np.ndarray:
    if len(levels) == 0 or h.size == 0:
        return np.zeros(len(levels), int)
    L = np.asarray(levels)[:, None]
    return ((l[None, :] <= L) & (h[None, :] >= L)).sum(axis=1)


def prepare_days(a: pd.DataFrame, b: pd.DataFrame, bin_size: float, max_lookback: int = 3,
                 lvn_depth: float = 0.7, lvn_window: int = 20, smooth_sigma: float = 1.0,
                 sp_min_bins: int = 3) -> List[DayContext]:
    """Freeze everything the model knows at 09:30 for each session.

    ``a`` (traded) and ``b`` (partner for SMT): 1-minute OHLCV, tz-aware
    index = bar *open* time. Only timestamps present in both are used.
    """
    idx = a.index.intersection(b.index)
    a, b = a.loc[idx], b.loc[idx]
    sess = session_dates(idx)
    ny = idx.tz_convert(NY)
    mins = (ny.hour * 60 + ny.minute).to_numpy()
    days = np.unique(sess)
    pos = {d: np.flatnonzero(sess == d) for d in days}
    H, Lo, V = a["high"].to_numpy(float), a["low"].to_numpy(float), a["volume"].to_numpy(float)
    prof: Dict[np.datetime64, Profile] = {}
    lvn_cache: Dict[np.datetime64, List[float]] = {}

    def full_profile(d):
        if d not in prof:
            r = pos[d]
            prof[d] = build_profile(H[r], Lo[r], V[r], bin_size, smooth_sigma)
            lvn_cache[d] = find_lvns(prof[d], lvn_depth, lvn_window)
        return prof[d], lvn_cache[d]

    out: List[DayContext] = []
    for n, d in enumerate(days):
        if n < max_lookback:
            continue
        r = pos[d]
        m = mins[r]
        # Overnight = before 09:30 but not after 17:00 of the previous day.
        on_mask = (m < RTH_OPEN) | (m >= 18 * 60)
        on = r[on_mask]
        rth = r[~on_mask & (m < RTH_CLOSE)]
        if rth.size < 300 or on.size < 300:
            continue  # holiday / half day / data hole
        i930 = rth[0]
        if mins[i930] != RTH_OPEN:
            continue
        prev = [days[n - k] for k in range(1, max_lookback + 1)]
        lvns: Dict[int, List[float]] = {}
        pre: Dict[int, np.ndarray] = {}
        pocs = []
        for k, dk in enumerate(prev, start=1):
            p, lv = full_profile(dk)
            lvns[k] = lv
            pocs.append(p.poc)
            # Bars after that session closed and before today's 09:30.
            after = np.concatenate([pos[days[n - j]] for j in range(k - 1, 0, -1)] + [on]) \
                if k > 1 else on
            pre[k] = _through_counts(lv, H[after], Lo[after])
        on_prof = build_profile(H[on], Lo[on], V[on], bin_size, smooth_sigma)
        lvns[0] = find_lvns(on_prof, lvn_depth, lvn_window)
        pre[0] = np.zeros(len(lvns[0]), int)
        pocs.append(on_prof.poc)

        # TPO bias sources.
        p1 = pos[prev[0]]
        m1 = mins[p1]
        prior_rth = p1[(m1 >= RTH_OPEN) & (m1 < RTH_CLOSE)]
        tpo_rth = build_tpo(a.iloc[prior_rth], bin_size) if prior_rth.size else None
        tpo_on = build_tpo(a.iloc[on], bin_size)
        upper = {"prior_rth": tpo_rth.upper_share() if tpo_rth is not None else 0.5,
                 "overnight": tpo_on.upper_share()}
        px = float(a["open"].iloc[i930])
        on_hi, on_lo = float(H[on].max()), float(Lo[on].min())
        zones = []
        if tpo_rth is not None:
            for zlo, zhi in single_print_zones(tpo_rth, sp_min_bins):
                if zhi < px and on_lo > zlo:      # below price, not filled overnight
                    zones.append((zlo, zhi))
                elif zlo > px and on_hi < zhi:    # above price, not filled overnight
                    zones.append((zlo, zhi))
        # Today's bars from 09:00 (SMT look-back) to 16:00.
        today = r[(m >= 9 * 60) & (m < RTH_CLOSE)]
        out.append(DayContext(
            day=pd.Timestamp(d).date(), minutes=mins[today],
            o=a["open"].to_numpy(float)[today], h=H[today], l=Lo[today],
            c=a["close"].to_numpy(float)[today],
            hb=b["high"].to_numpy(float)[today], lb=b["low"].to_numpy(float)[today],
            i0=int(np.flatnonzero(mins[today] == RTH_OPEN)[0]), price_0930=px,
            lvns=lvns, pre_counts=pre, pocs=pocs, tpo_upper=upper, sp_zones=zones,
            bin_size=bin_size, ts=idx[today]))
    return out


# --------------------------------------------------------------------------
# Level selection and bias
# --------------------------------------------------------------------------

def day_levels(ctx: DayContext, p: LedgeParams) -> tuple[np.ndarray, np.ndarray]:
    """(level prices, bars already through them) after the alignment filter."""
    srcs = [0] + list(range(1, p.lookback_sessions + 1))
    tol = p.align_tol_bins * ctx.bin_size + 1e-9
    prices, counts = [], []
    for k in srcs:
        for lv, cnt in zip(ctx.lvns.get(k, []), ctx.pre_counts.get(k, [])):
            if p.align:
                others = [x for j in srcs if j != k for x in ctx.lvns.get(j, [])]
                if not any(abs(lv - x) <= tol for x in others):
                    continue
            prices.append(lv)
            counts.append(cnt)
    if not prices:
        return np.zeros(0), np.zeros(0, int)
    order = np.argsort(prices)
    prices, counts = np.asarray(prices)[order], np.asarray(counts)[order]
    # Merge near-duplicates (aligned levels show up once per profile).
    keep_p, keep_c = [prices[0]], [counts[0]]
    for x, cnt in zip(prices[1:], counts[1:]):
        if x - keep_p[-1] <= tol:
            keep_c[-1] = max(keep_c[-1], cnt)
            continue
        keep_p.append(x)
        keep_c.append(cnt)
    return np.asarray(keep_p), np.asarray(keep_c, int)


def day_bias(ctx: DayContext, p: LedgeParams) -> int:
    u = ctx.tpo_upper[p.tpo_source]
    bias = 1 if u >= 0.5 + p.bias_thr else -1 if u <= 0.5 - p.bias_thr else 0
    if bias and p.sp_mode == "confirm":
        vote = sum(1 if hi < ctx.price_0930 else -1 for lo, hi in ctx.sp_zones)
        if vote * bias < 0:
            return 0
    return bias


# --------------------------------------------------------------------------
# Simulator
# --------------------------------------------------------------------------

@dataclass
class Costs:
    tick_size: float
    tick_value: float
    fees_round_turn: float
    slippage_ticks: float = 1.0

    @property
    def point_value(self) -> float:
        return self.tick_value / self.tick_size


def _round(x: float, tick: float) -> float:
    return round(round(x / tick) * tick, 10)


def run_ledge(days: Sequence[DayContext], p: LedgeParams, costs: Costs,
              level_override: Optional[Callable[[DayContext, np.ndarray], np.ndarray]] = None,
              bias_override: Optional[Callable[[DayContext], int]] = None) -> List[Trade]:
    """Simulate the model day by day. ``level_override`` / ``bias_override``
    swap in random levels or directions for the control experiments."""
    trades: List[Trade] = []
    tick = costs.tick_size
    for ctx in days:
        bias = bias_override(ctx) if bias_override else day_bias(ctx, p)
        if bias == 0:
            continue
        levels, pre = day_levels(ctx, p)
        if level_override is not None:
            levels = np.sort(level_override(ctx, levels))
            pre = np.zeros(levels.size, int)
        if levels.size == 0:
            continue
        o, h, l, c, mins = ctx.o, ctx.h, ctx.l, ctx.c, ctx.minutes
        stop_pts = max(_round(ctx.price_0930 * p.stop_bps / 1e4, tick), 2 * tick)
        through = p.through_ticks * tick
        used = np.zeros(levels.size, bool)
        live = pre.copy()
        n_today = 0
        i = max(ctx.i0, int(np.searchsorted(mins, p.window_start)))
        # bars between 09:30 and the window start still count towards deletion
        for q in range(ctx.i0, i):
            live += (l[q] <= levels) & (h[q] >= levels)
        while i < len(c) and mins[i] < p.window_end and n_today < p.max_trades:
            # Levels consolidated through before this bar are gone.
            active = ~used & ((p.consol_bars <= 0) | (live < p.consol_bars))
            entry = None
            if bias > 0:
                cand = np.flatnonzero(active & (levels < c[i - 1]) & (l[i] <= levels))
                cand = cand[np.argsort(-levels[cand])]          # highest level is hit first
            else:
                cand = np.flatnonzero(active & (levels > c[i - 1]) & (h[i] >= levels))
                cand = cand[np.argsort(levels[cand])]
            for j in cand:
                L = levels[j]
                stop = L - bias * stop_pts
                risk = stop_pts
                if p.avoid_poc and any(0 < (x - L) * bias < p.poc_room_r * risk for x in ctx.pocs):
                    used[j] = True
                    continue
                if p.smt_mode == "off":
                    if (bias > 0 and (o[i] < L or l[i] > L - through)) or \
                       (bias < 0 and (o[i] > L or h[i] < L + through)):
                        continue  # gapped past, or no trade-through: no fill
                    used[j] = True
                    entry = (i, L, stop, False, L)
                    break
                used[j] = True
                fn = ismt if p.smt_mode == "ismt" else smt
                for k in range(i, min(i + p.smt_wait + 1, len(c))):
                    if (bias > 0 and l[k] <= stop) or (bias < 0 and h[k] >= stop):
                        break
                    if fn(l, h, ctx.lb, ctx.hb, k) == bias:
                        px = c[k] + bias * costs.slippage_ticks * tick
                        # Skip if the confirmation came too far from the
                        # level (risk more than doubled) or almost at the stop.
                        if 0.5 * stop_pts <= (px - stop) * bias <= 2 * stop_pts:
                            entry = (k, px, stop, True, L)
                        break
                if entry:
                    break
            # update "bars through level" with this bar (known after it closes)
            live += (l[i] <= levels) & (h[i] >= levels)
            if entry is None:
                i += 1
                continue
            k, px, stop, market, L = entry
            risk = abs(px - stop)
            target = px + bias * p.target_r * risk
            if p.use_sp_target:
                if bias > 0:
                    ups = [lo for lo, hi in ctx.sp_zones if lo - px >= risk]
                    if ups:
                        target = min(ups)
                else:
                    dns = [hi for lo, hi in ctx.sp_zones if px - hi >= risk]
                    if dns:
                        target = max(dns)
            slip_ticks = costs.slippage_ticks if market else 0.0
            # Same-bar stop on a limit fill: assume the worst.
            if not market and ((bias > 0 and l[k] <= stop) or (bias < 0 and h[k] >= stop)):
                ex, reason, xk = stop - bias * costs.slippage_ticks * tick, "stop", k
                slip_ticks += costs.slippage_ticks
            else:
                ex = reason = None
                xk = k
                for q in range(k + 1, len(c)):
                    xk = q
                    if (bias > 0 and l[q] <= stop) or (bias < 0 and h[q] >= stop):
                        ex, reason = stop - bias * costs.slippage_ticks * tick, "stop"
                        slip_ticks += costs.slippage_ticks
                        break
                    if (bias > 0 and h[q] >= target) or (bias < 0 and l[q] <= target):
                        ex, reason = target, "target"
                        break
                    if mins[q] - mins[k] >= p.max_hold or mins[q] >= LAST_EXIT:
                        ex, reason = c[q] - bias * costs.slippage_ticks * tick, "time"
                        slip_ticks += costs.slippage_ticks
                        break
                if ex is None:
                    ex, reason = c[xk] - bias * costs.slippage_ticks * tick, "time"
                    slip_ticks += costs.slippage_ticks
            pts = (ex - px) * bias
            pnl = pts * costs.point_value - costs.fees_round_turn
            r = pnl / (risk * costs.point_value)
            trades.append(Trade(ctx.day, bias, ctx.ts[k], px, stop, target, ctx.ts[xk], ex,
                                reason, L, pnl, r))
            n_today += 1
            # Levels keep counting bars while we were in the trade.
            for q in range(i + 1, xk + 1):
                live += (l[q] <= levels) & (h[q] >= levels)
            i = xk + 1
    return trades


def daily_r(trades: Sequence[Trade], days: Sequence[DayContext]) -> pd.Series:
    """R per session (0 on days without trades): the return series used for
    Sharpe, deflated Sharpe and PBO."""
    s = pd.Series(0.0, index=pd.Index([d.day for d in days], name="day"))
    for t in trades:
        s[t.day] += t.r
    return s
