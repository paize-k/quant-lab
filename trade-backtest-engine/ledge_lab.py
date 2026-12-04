#!/usr/bin/env python
"""Does the volume-profile "ledge" model have an edge? An honest test.

    python fetch_cme_1m.py          # once: free ES/NQ 1-minute bars with real volume
    python ledge_lab.py             # writes reports/ledge_model.html

The model (a TikTok write-up, "wicked's trading model") is turned into rules
in ``quant_lab.futures.volume_profile.ledge``. This script asks four
questions, from the most basic to the most specific:

1. **Is the 1-minute volume profile good enough?** Profiles and LVNs built
   from 1-minute bars are compared with ones built from 1-second bars over
   the same minutes (ES, 2026-03-09 to 04-15, partial days).
2. **Do ledges get respected at all?** Every first touch of an LVN during
   the New York session is scored: does price move ``X`` away in the bounce
   direction before it moves ``X`` through the level? The same is done for
   random levels placed at the same distances from the open. If LVNs are
   special, they should bounce more often than random prices, and more so
   right after 09:30, as the write-up claims.
3. **Does the full model make money after costs?** A pre-registered
   "by the book" setting (every filter on, the 3-step single print + ISMT +
   LVN entry) and a "loose" setting (raw LVNs, no SMT; many more trades) are
   run on ES and NQ with MES/MNQ costs. Each is compared with 300 runs on
   random levels and 300 runs with a random daily direction.
4. **Can tuning find something?** A grid of 768 settings per market, with
   deflated Sharpe (charged for every setting tried), PBO and an anchored
   walk-forward that picks the setting on past days only.

Caveat that dominates everything: the free data covers ~57 sessions. That is
enough to reject a large, reliable edge, not enough to prove a small one.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import html
import io
import itertools
import sys
import time as _time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from quant_lab.core.overfit import deflated_sharpe, pbo  # noqa: E402
from quant_lab.futures.config.contracts import get_contract  # noqa: E402
from quant_lab.futures.volume_profile.ledge import (  # noqa: E402
    Costs, DayContext, LedgeParams, Trade, daily_r, day_levels, prepare_days, run_ledge,
)
from quant_lab.futures.volume_profile.profile import (  # noqa: E402
    NY, build_profile, find_lvns, profile_from_ticks, session_dates,
)

SEED = 20261203
ANN = np.sqrt(252)

# Pre-registered settings, fixed before any result was looked at.
BOOK = LedgeParams()   # every filter on: align, POC room, deletion, TPO + single prints, ISMT
BOOK_NO_SMT = dataclasses.replace(BOOK, smt_mode="off")   # single print + LVN, limit order at the level
LOOSE = dataclasses.replace(BOOK, align=False, sp_mode="ignore", smt_mode="off")

GRID = {
    "align": [True, False],
    "avoid_poc": [True, False],
    "consol_bars": [0, 30],
    "tpo_source": ["prior_rth", "overnight"],
    "sp_mode": ["ignore", "confirm"],
    "smt_mode": ["off", "ismt", "smt"],
    "stop_bps": [4.0, 8.0],
    "target_r": [1.5, 3.0],
    "window_end": [10 * 60, 11 * 60],
}


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------

def load_cme(sym: str) -> pd.DataFrame:
    files = sorted((HERE / "data" / "cme_1m").glob(f"{sym}_1min_*.csv"))
    if not files:
        raise SystemExit(f"no data/cme_1m/{sym}_1min_*.csv: run python fetch_cme_1m.py first")
    d = pd.read_csv(files[-1], parse_dates=["datetime"]).set_index("datetime")
    d.index = d.index.tz_localize("UTC")
    return d[["open", "high", "low", "close", "volume"]].astype(float)


def load_lse(short: str) -> pd.DataFrame:
    """10 years of 1-minute ES/NQ from London Strategic Edge (python lse_convert.py)."""
    path = HERE / "data" / "lse" / f"{short}_1min.csv"
    if not path.exists():
        raise SystemExit(f"missing {path}: download the LSE raw files and run python lse_convert.py")
    d = pd.read_csv(path, parse_dates=["datetime"]).set_index("datetime")
    d.index = d.index.tz_localize("UTC")
    return d[["open", "high", "low", "close", "volume"]].astype(float)


def load_oanda(inst: str) -> pd.DataFrame:
    path = HERE / "data" / "oanda" / f"{inst}_M1.csv"
    if not path.exists():
        raise SystemExit(f"missing {path}: python fetch_forex_history.py --pairs {inst} --granularity M1 --days 730")
    d = pd.read_csv(path, index_col=0, parse_dates=True)
    d.index = pd.DatetimeIndex(d.index).tz_convert("UTC") - pd.Timedelta(minutes=1)  # OANDA files are close-labelled
    return d[["open", "high", "low", "close", "volume"]].astype(float)


def markets(source: str):
    """name -> (traded bars, partner bars, profile bin, costs)."""
    mes, mnq = get_contract("MES"), get_contract("MNQ")
    c_es = Costs(mes.tick_size, mes.tick_value, mes.round_trip_fees(1), mes.slippage_ticks)
    c_nq = Costs(mnq.tick_size, mnq.tick_value, mnq.round_trip_fees(1), mnq.slippage_ticks)
    if source == "oanda":
        es, nq = load_oanda("SPX500_USD"), load_oanda("NAS100_USD")
    elif source == "lse":
        es, nq = load_lse("ES"), load_lse("NQ")
    else:
        es, nq = load_cme("ES"), load_cme("NQ")
    return {"ES": (es, nq, 1.0, c_es), "NQ": (nq, es, 3.75, c_nq)}


# --------------------------------------------------------------------------
# Small stats helpers
# --------------------------------------------------------------------------

def sharpe(x: pd.Series) -> float:
    sd = x.std(ddof=1)
    return float(x.mean() / sd * ANN) if sd > 0 else float("nan")


def boot_ci(r: np.ndarray, n: int = 4000, seed: int = SEED) -> tuple:
    if r.size < 3:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    m = rng.choice(r, (n, r.size)).mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarize(trades: Sequence[Trade], days: Sequence[DayContext]) -> dict:
    r = np.array([t.r for t in trades])
    usd = np.array([t.pnl_usd for t in trades])
    d = daily_r(trades, days)
    lo, hi = boot_ci(r)
    return {"trades": len(trades), "win": float((r > 0).mean()) if r.size else float("nan"),
            "mean_r": float(r.mean()) if r.size else float("nan"), "ci": (lo, hi),
            "total_r": float(r.sum()), "usd": float(usd.sum()), "sharpe": sharpe(d)}


# --------------------------------------------------------------------------
# 1. Is the 1-minute profile good enough?
# --------------------------------------------------------------------------

def approx_check() -> dict | None:
    files = sorted((HERE / "data" / "cme_1s").glob("ES_tick_*.csv"))
    if not files:
        return None
    s1 = pd.read_csv(files[-1], parse_dates=["datetime"]).set_index("datetime")
    m1 = load_cme("ES")
    m1.index = m1.index.tz_localize(None)
    corr, match, n_l1, n_l2 = [], [], 0, 0
    for day, x in s1.groupby(s1.index.date):
        # minutes fully covered by the 1-second sample
        mins = x.index.floor("1min")
        cov = pd.Series(1, index=mins).groupby(level=0).size()
        keep = cov.index[(cov.index > mins.min()) & (cov.index < mins.max())]
        y = m1.loc[m1.index.isin(keep)]
        x = x[mins.isin(keep)]
        if len(y) < 120:
            continue
        p_fine = build_profile(x.high.values, x.low.values, x.volume.values, 1.0, 1.0)
        p_min = build_profile(y.high.values, y.low.values, y.volume.values, 1.0, 1.0)
        lo = min(p_fine.lo_bin, p_min.lo_bin)
        hi = max(p_fine.lo_bin + p_fine.volume.size, p_min.lo_bin + p_min.volume.size)
        a = np.zeros(hi - lo)
        b = np.zeros(hi - lo)
        a[p_fine.lo_bin - lo:p_fine.lo_bin - lo + p_fine.volume.size] = p_fine.smooth
        b[p_min.lo_bin - lo:p_min.lo_bin - lo + p_min.volume.size] = p_min.smooth
        corr.append(np.corrcoef(a, b)[0, 1])
        l_fine, l_min = find_lvns(p_fine, 0.7, 20), find_lvns(p_min, 0.7, 20)
        n_l1 += len(l_min)
        n_l2 += len(l_fine)
        match += [min(abs(v - w) for w in l_fine) <= 2.0 if l_fine else False for v in l_min]
    return {"days": len(corr), "corr": float(np.median(corr)) if corr else float("nan"),
            "lvn_match": float(np.mean(match)) if match else float("nan"),
            "lvns_1m": n_l1, "lvns_1s": n_l2}


# --------------------------------------------------------------------------
# 2. Do ledges get respected? (event study)
# --------------------------------------------------------------------------

def _offset_pool(days: Sequence[DayContext], p: LedgeParams) -> np.ndarray:
    return np.concatenate([np.abs(day_levels(d, p)[0] - d.price_0930) for d in days] + [np.zeros(0)])


def random_levels_fn(pool: np.ndarray, rng: np.random.Generator):
    def f(ctx: DayContext, real: np.ndarray) -> np.ndarray:
        n = real.size
        if n == 0 or pool.size == 0:
            return real
        off = rng.choice(pool, n) * rng.choice([-1.0, 1.0], n)
        return np.round((ctx.price_0930 + off) / ctx.bin_size) * ctx.bin_size
    return f


def touches(days: Sequence[DayContext], p: LedgeParams, level_fn=None, x_bps: float = 6.0,
            horizon: int = 60) -> pd.DataFrame:
    """First touch of each level after 09:30: bounce (+X first) or break."""
    rows = []
    for ctx in days:
        lv, _ = day_levels(ctx, p)
        if level_fn is not None:
            lv = level_fn(ctx, lv)
        x = ctx.price_0930 * x_bps / 1e4
        h, l, c, m = ctx.h, ctx.l, ctx.c, ctx.minutes
        for L in lv:
            for i in range(ctx.i0, len(c)):
                if c[i - 1] > L >= l[i]:
                    side = 1
                elif c[i - 1] < L <= h[i]:
                    side = -1
                else:
                    continue
                res = 0
                if (side > 0 and l[i] <= L - x) or (side < 0 and h[i] >= L + x):
                    res = -1
                else:
                    for q in range(i + 1, min(i + 1 + horizon, len(c))):
                        brk = l[q] <= L - x if side > 0 else h[q] >= L + x
                        bnc = h[q] >= L + x if side > 0 else l[q] <= L - x
                        if brk:
                            res = -1
                            break
                        if bnc:
                            res = 1
                            break
                rows.append({"day": ctx.day, "minute": int(m[i]), "result": res})
                break
    return pd.DataFrame(rows, columns=["day", "minute", "result"])


def bounce_rate(df: pd.DataFrame, lo: int, hi: int) -> tuple:
    s = df[(df.minute >= lo) & (df.minute < hi) & (df.result != 0)]
    return (float((s.result > 0).mean()) if len(s) else float("nan"), len(s))


BUCKETS = [("09:30-10:30", 570, 630), ("10:30-16:00", 630, 960), ("all day", 570, 960)]


def event_study(days, p, n_random: int = 200) -> List[dict]:
    real = touches(days, p)
    pool = _offset_pool(days, p)
    rng = np.random.default_rng(SEED)
    rand = [touches(days, p, random_levels_fn(pool, rng)) for _ in range(n_random)]
    out = []
    for name, lo, hi in BUCKETS:
        rate, n = bounce_rate(real, lo, hi)
        rr = np.array([bounce_rate(d, lo, hi)[0] for d in rand])
        rr = rr[np.isfinite(rr)]
        out.append({"bucket": name, "rate": rate, "n": n, "rand": float(np.mean(rr)) if rr.size else float("nan"),
                    "p": float((rr >= rate).mean()) if rr.size else float("nan")})
    return out


# --------------------------------------------------------------------------
# 3 + 4. Model, controls, grid
# --------------------------------------------------------------------------

def controls(days, p, costs, n: int = 300) -> dict:
    real = run_ledge(days, p, costs)
    tot = sum(t.r for t in real)
    pool = _offset_pool(days, p)
    rng = np.random.default_rng(SEED)
    lv = np.array([sum(t.r for t in run_ledge(days, p, costs, level_override=random_levels_fn(pool, rng)))
                   for _ in range(n)])
    dr = np.array([sum(t.r for t in run_ledge(days, p, costs,
                                              bias_override=lambda ctx: int(rng.choice([-1, 1]))))
                   for _ in range(n)])
    return {"total": tot, "lvl_mean": float(lv.mean()), "lvl_p": float((lv >= tot).mean()),
            "dir_mean": float(dr.mean()), "dir_p": float((dr >= tot).mean())}


def grid_params() -> List[LedgeParams]:
    keys = list(GRID)
    return [dataclasses.replace(BOOK, **dict(zip(keys, vals))) for vals in itertools.product(*GRID.values())]


def walk_forward(table: pd.DataFrame, trades_per: Dict[int, pd.Series], first_train: int = 27,
                 step: int = 10, min_trades: int = 5) -> tuple[pd.Series, List[str]]:
    """Anchored: choose the best in-sample Sharpe (>= min_trades) on days
    [0, t), trade it on [t, t+step), repeat."""
    oos, notes = [], []
    n = len(table)
    for t in range(first_train, n, step):
        tr = table.iloc[:t]
        cnt = pd.DataFrame({k: v.iloc[:t] for k, v in trades_per.items()}).sum()
        sd = tr.std(ddof=1).replace(0, np.nan)
        score = (tr.mean() / sd).where(cnt >= min_trades)
        if score.notna().sum() == 0:
            continue
        best = int(score.idxmax())
        oos.append(table.iloc[t:t + step][best])
        notes.append(f"days {t}-{min(t + step, n) - 1}: setting #{best}")
    return (pd.concat(oos) if oos else pd.Series(dtype=float)), notes


def run_grid(days, costs, params: List[LedgeParams]):
    cols, counts = {}, {}
    for k, p in enumerate(params):
        tr = run_ledge(days, p, costs)
        cols[k] = daily_r(tr, days)
        c = pd.Series(0.0, index=cols[k].index)
        for t in tr:
            c[t.day] += 1
        counts[k] = c
    return pd.DataFrame(cols), counts


def analyse_grid(table: pd.DataFrame, counts) -> dict:
    n_tr = pd.DataFrame(counts).sum()
    sh = table.mean() / table.std(ddof=1).replace(0, np.nan)
    sh_ok = sh.where(n_tr >= 10)
    best = int(sh_ok.idxmax())
    ds = deflated_sharpe(table[best].to_numpy(), sh.dropna().to_numpy())
    wf, notes = walk_forward(table, counts)
    return {"best": best, "best_sharpe": float(sh_ok[best] * ANN), "best_trades": int(n_tr[best]),
            "best_total": float(table[best].sum()), "dsr": ds.probability, "n_trials": ds.n_trials,
            "pbo": pbo(table.loc[:, n_tr >= 10], n_splits=6),
            "share_positive": float((table.loc[:, n_tr >= 10].sum() > 0).mean()),
            "median_total": float(table.loc[:, n_tr >= 10].sum().median()),
            "wf_total": float(wf.sum()), "wf_sharpe": sharpe(wf) if len(wf) > 2 else float("nan"),
            "wf_days": len(wf), "wf_notes": notes}


def ablation(days, costs) -> List[tuple]:
    steps = [("by the book (all filters, ISMT)", BOOK),
             ("  no alignment filter", dataclasses.replace(BOOK, align=False)),
             ("  no POC-room filter", dataclasses.replace(BOOK, avoid_poc=False)),
             ("  never delete levels", dataclasses.replace(BOOK, consol_bars=0)),
             ("  single prints ignored", dataclasses.replace(BOOK, sp_mode="ignore")),
             ("  bias from overnight TPO", dataclasses.replace(BOOK, tpo_source="overnight")),
             ("  SMT instead of ISMT", dataclasses.replace(BOOK, smt_mode="smt")),
             ("  no SMT (limit at the level)", dataclasses.replace(BOOK, smt_mode="off")),
             ("loose (raw LVNs, TPO bias only)", LOOSE),
             ("  loose, 10:30-12:00 instead", dataclasses.replace(LOOSE, window_start=630, window_end=720)),
             ("  loose, 12:00-15:00 instead", dataclasses.replace(LOOSE, window_start=720, window_end=900))]
    return [(name, summarize(run_ledge(days, p, costs), days)) for name, p in steps]


# --------------------------------------------------------------------------
# Charts
# --------------------------------------------------------------------------

def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return "<img alt='chart' style='max-width:100%' src='data:image/png;base64," + \
        base64.b64encode(buf.getvalue()).decode() + "'>"


def example_chart(a: pd.DataFrame, day: DayContext, bin_size: float) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sess = session_dates(a.index)
    prev = np.unique(sess)[np.searchsorted(np.unique(sess), np.datetime64(day.day)) - 1]
    x = a[sess == prev]
    p = build_profile(x.high.values, x.low.values, x.volume.values, bin_size, 1.0)
    lv = find_lvns(p, 0.7, 20)
    val, vah = p.value_area()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5), sharey=True, gridspec_kw={"width_ratios": [1, 2]})
    ax1.barh(p.prices, p.volume, height=bin_size, color="#9aa5b1")
    ax1.plot(p.smooth, p.prices, color="#1f5fa8", lw=1.2)
    ax1.invert_xaxis()
    for v in lv:
        ax1.axhline(v, color="#d9480f", lw=1, ls="--")
        ax2.axhline(v, color="#d9480f", lw=1, ls="--")
    ax1.axhline(p.poc, color="#2b8a3e", lw=2)
    ax2.axhline(p.poc, color="#2b8a3e", lw=2)
    ax1.axhspan(val, vah, color="#2b8a3e", alpha=0.08)
    ax1.set_title(f"Session {pd.Timestamp(prev).date()} volume profile\nPOC green, LVNs orange dashed")
    t = pd.DatetimeIndex(day.ts).tz_convert(NY)
    ax2.plot(t, day.c, color="#212529", lw=1)
    ax2.axvline(t[day.i0], color="#868e96", lw=1)
    ax2.set_title(f"{day.day}: next day's price, 09:00-16:00 New York")
    fig.autofmt_xdate()
    return _png(fig)


def equity_chart(series: Dict[str, pd.Series]) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for name, s in series.items():
        ax.plot(pd.to_datetime(s.index), s.cumsum().values, label=name, lw=1.4)
    ax.axhline(0, color="#adb5bd", lw=1)
    ax.set_ylabel("cumulative R")
    ax.legend(fontsize=8)
    return _png(fig)


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------

def f(x, d=2, pct=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x * 100:.0f}%" if pct else f"{x:.{d}f}"


def write_report(path: Path, ctx: dict) -> None:
    S = []
    ap = ctx["approx"]
    S.append("<h2>1. Is a profile from 1-minute bars good enough?</h2>")
    if ap:
        S.append(f"<p>On {ap['days']} ES days with 1-second bars, the 1-minute profile's shape matched the 1-second "
                 f"profile with a median correlation of <b>{f(ap['corr'])}</b>, and <b>{f(ap['lvn_match'], pct=True)}</b> "
                 f"of the 1-minute LVNs had a 1-second LVN within 2 points ({ap['lvns_1m']} vs {ap['lvns_1s']} LVNs). "
                 "The approximation moves levels a little but does not invent them.</p>")
    else:
        S.append("<p class=mut>Skipped: no 1-second sample in data/cme_1s.</p>")

    S.append("<h2>2. Do ledges get respected more than random prices?</h2>"
             "<p>First touch of each loose LVN (no alignment filter) after 09:30. A bounce = price moves 6 bps "
             "(about 4 ES points, 15 NQ points) away in the bounce direction before 6 bps through, within 60 minutes. "
             "Random = same number of levels per day at the same distances from the open, 200 repeats. "
             "p = share of random repeats that bounced at least as often.</p><table><tr><th>market</th><th>window</th>"
             "<th>LVN bounce rate</th><th>touches</th><th>random levels</th><th>p</th></tr>")
    for m, rows in ctx["events"].items():
        for r in rows:
            S.append(f"<tr><td>{m}</td><td>{r['bucket']}</td><td>{f(r['rate'], pct=True)}</td><td>{r['n']}</td>"
                     f"<td>{f(r['rand'], pct=True)}</td><td>{f(r['p'])}</td></tr>")
    S.append("</table>")

    S.append("<h2>3. The model after costs</h2><p>One MES or MNQ contract per trade, $1.90 round turn, "
             "1 tick slippage on market and stop orders, limits fill only on a 1-tick trade-through, stop assumed "
             "first when stop and target share a bar. R = profit / initial risk. CI = 95% bootstrap interval of mean R.</p>"
             "<table><tr><th>market</th><th>setting</th><th>trades</th><th>win</th><th>mean R</th><th>95% CI</th>"
             "<th>total R</th><th>$ / contract</th><th>Sharpe (daily, ann.)</th></tr>")
    for m, rows in ctx["ablation"].items():
        for name, s in rows:
            S.append(f"<tr><td>{m}</td><td style='white-space:pre'>{html.escape(name)}</td><td>{s['trades']}</td>"
                     f"<td>{f(s['win'], pct=True)}</td><td>{f(s['mean_r'])}</td>"
                     f"<td>{f(s['ci'][0])} to {f(s['ci'][1])}</td><td>{f(s['total_r'], 1)}</td>"
                     f"<td>{f(s['usd'], 0)}</td><td>{f(s['sharpe'])}</td></tr>")
    S.append("</table><h3>Against random levels and random direction</h3><table><tr><th>market</th><th>setting</th>"
             "<th>total R</th><th>random levels: mean</th><th>p</th><th>random direction: mean</th><th>p</th></tr>")
    for (m, name), c in ctx["controls"].items():
        S.append(f"<tr><td>{m}</td><td>{name}</td><td>{f(c['total'], 1)}</td><td>{f(c['lvl_mean'], 1)}</td>"
                 f"<td>{f(c['lvl_p'])}</td><td>{f(c['dir_mean'], 1)}</td><td>{f(c['dir_p'])}</td></tr>")
    S.append("</table>" + ctx["equity"])

    S.append("<h2>4. Tuning: grid, deflated Sharpe, PBO, walk-forward</h2>"
             f"<p>{ctx['n_grid']} settings per market (alignment, POC room, deletion, TPO source, single prints, "
             "SMT mode, stop, target, window end). Settings with fewer than 10 trades are left out of the best pick "
             "and PBO.</p><table><tr><th>market</th><th>best Sharpe</th><th>its trades</th><th>its total R</th>"
             "<th>deflated Sharpe</th><th>PBO</th><th>settings with total R &gt; 0</th><th>median total R</th>"
             "<th>walk-forward total R</th><th>WF days</th></tr>")
    for m, g in ctx["grid"].items():
        S.append(f"<tr><td>{m}</td><td>{f(g['best_sharpe'])}</td><td>{g['best_trades']}</td><td>{f(g['best_total'], 1)}</td>"
                 f"<td>{f(g['dsr'])}</td><td>{f(g['pbo'])}</td><td>{f(g['share_positive'], pct=True)}</td>"
                 f"<td>{f(g['median_total'], 1)}</td><td>{f(g['wf_total'], 1)}</td><td>{g['wf_days']}</td></tr>")
    S.append("</table>")
    for m, g in ctx["grid"].items():
        S.append(f"<p class=mut>{m} best setting: {html.escape(ctx['labels'][g['best']])}. Walk-forward picks: "
                 f"{html.escape('; '.join(g['wf_notes']))}</p>")
    S.append("<h2>Example day</h2>" + ctx["example"])

    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>Ledge model lab</title>
<style>:root{{--bg:#fff;--fg:#1d2433;--mut:#667085;--line:#e4e7ec}}
@media (prefers-color-scheme:dark){{:root{{--bg:#11151c;--fg:#e6e9ef;--mut:#98a2b3;--line:#2a313c}}}}
body{{background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,sans-serif;margin:0}}
main{{max-width:1050px;margin:auto;padding:16px}} table{{border-collapse:collapse;margin:8px 0 16px;display:block;overflow-x:auto}}
td,th{{border-bottom:1px solid var(--line);padding:4px 8px;text-align:right}} td:nth-child(-n+2),th:nth-child(-n+2){{text-align:left}}
.mut{{color:var(--mut);font-size:13px}} .box{{border:1px solid var(--line);border-radius:8px;padding:8px 14px}}</style></head>
<body><main><h1>Volume-profile ledge model: honest test</h1>
<p class=mut>Data: {html.escape(ctx['data_note'])}. Generated {pd.Timestamp.now():%Y-%m-%d %H:%M}.</p>
<div class=box><b>Verdict.</b> {ctx['verdict']}</div>
{''.join(S)}
</main></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")


def verdict(ctx) -> str:
    g = ctx["grid"]
    book = {m: dict(rows)["by the book (all filters, ISMT)"] for m, rows in ctx["ablation"].items()}
    loose = {m: dict(rows)["loose (raw LVNs, TPO bias only)"] for m, rows in ctx["ablation"].items()}
    parts = [f"By the book the model took only {sum(b['trades'] for b in book.values())} trades on ES+NQ in "
             f"{ctx['n_days']} sessions (total {f(sum(b['total_r'] for b in book.values()), 1)}R): far too few to judge. "
             f"The loose version took {sum(x['trades'] for x in loose.values())} trades for "
             f"{f(sum(x['total_r'] for x in loose.values()), 1)}R after costs."]
    best_dsr = max(x["dsr"] for x in g.values() if np.isfinite(x["dsr"]))
    parts.append(f"The best tuned setting's deflated Sharpe is at most {f(best_dsr)} "
                 "(0.95 would be convincing) and the walk-forward totals are "
                 + ", ".join(f"{m} {f(x['wf_total'], 1)}R" for m, x in g.items()) + ".")
    years = ctx["n_days"] / 252
    span = f"~{years:.0f} years" if years >= 1.5 else f"~{ctx['n_days'] / 21:.0f} months"
    parts.append(f"Read with the data length in mind ({span}, {ctx['n_days']} sessions): a few months can reject "
                 "only a large edge, several years can also reject a small one. See section 2 for whether LVNs "
                 "are respected at all.")
    return " ".join(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["cme", "oanda", "lse"], default="cme")
    ap.add_argument("--out", default=str(HERE / "reports" / "ledge_model.html"))
    ap.add_argument("--quick", action="store_true", help="fewer random repeats and a smaller grid (smoke test)")
    a = ap.parse_args(argv)
    t0 = _time.time()
    mk = markets(a.source)
    params = grid_params()
    if a.quick:
        params = params[::16]
    n_rand = 20 if a.quick else 300
    ctx = {"events": {}, "ablation": {}, "controls": {}, "grid": {}, "n_grid": len(params),
           "labels": [p.label() for p in params]}
    eq = {}
    all_days = {}
    for name, (bars, partner, bin_size, costs) in mk.items():
        days = prepare_days(bars, partner, bin_size)
        all_days[name] = days
        print(f"{name}: {len(days)} sessions {days[0].day} to {days[-1].day}", file=sys.stderr)
        ctx["events"][name] = event_study(days, LOOSE, n_random=20 if a.quick else 200)
        ctx["ablation"][name] = ablation(days, costs)
        for label, p in (("by the book", BOOK), ("book without SMT", BOOK_NO_SMT), ("loose", LOOSE)):
            ctx["controls"][(name, label)] = controls(days, p, costs, n=n_rand)
            if p is not BOOK:  # the full model trades too rarely to draw
                eq[f"{name} {label}"] = daily_r(run_ledge(days, p, costs), days)
        table, counts = run_grid(days, costs, params)
        ctx["grid"][name] = analyse_grid(table, counts)
        print(f"  done in {_time.time() - t0:.0f}s", file=sys.stderr)
    ctx["approx"] = approx_check() if a.source == "cme" else None
    ctx["equity"] = equity_chart(eq)
    es_days = all_days["ES"]
    ex = max(es_days, key=lambda d: len(day_levels(d, LOOSE)[0]))
    ctx["example"] = example_chart(mk["ES"][0], ex, 1.0)
    ctx["n_days"] = len(es_days)
    ctx["data_note"] = ("ES/NQ June-2026 futures 1-minute bars with exchange volume (TopstepX via "
                        "github.com/axb0306/cme-futures-ohlc), "
                        f"{es_days[0].day} to {es_days[-1].day}" if a.source == "cme"
                        else "ES/NQ continuous futures 1-minute bars with exchange volume (London Strategic Edge), "
                        f"{es_days[0].day} to {es_days[-1].day}" if a.source == "lse"
                        else "OANDA SPX500_USD / NAS100_USD M1 CFD bars, tick volume as a proxy")
    ctx["verdict"] = verdict(ctx)
    write_report(Path(a.out), ctx)
    print(ctx["verdict"], file=sys.stderr)
    print(f"wrote {a.out} in {_time.time() - t0:.0f}s", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
