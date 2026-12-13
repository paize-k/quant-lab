#!/usr/bin/env python
"""Does the "12 exact rules" gold overnight-range breakout have an edge?

    python overnight_lab.py --idea gold-overnight-breakout     # writes reports/overnight.txt

Rules: quant_lab/forex/overnight_breakout.py. A viewer's gold strategy shown in
a quantlabs TikTok (Dec 2026): overnight range 00:00-05:55 UTC, a 06:00 candle
that points with the 61-day trend, has a body of 30%+ of its range, closes
still inside the overnight range and at least 82% of the way towards the
breakout side, a range under 3.4x typical, then a stop order at the range
edge, stop 0.75 x range, target 3R, stop locked to +1R once +2R is reached.
The video showed it shining in 2024-2026 and losing 17.9R in 2023.

Same bar as every other test (docs/strategy-scoreboard.md):

1. **Grid** around the exact numbers: body 0.2/0.3/0.4, range cap 2.5/3.4/5x,
   trend 20/61/120 days, position 0.7/0.82/0.9, stop 0.5/0.75/1.0 x range =
   243 settings. Anchored walk-forward, deflated Sharpe, PBO.
2. **Costs**: OANDA bid/ask at every fill (R net); R mid is the same at mid.
3. **The exact rules**, year by year, and 2019-2023 (not in the viewer's
   backtest) against 2024-2026 (in it).
4. **Baselines** for the exact rules: every day's breakout in the 06:00
   candle's direction with no filters; the same number of those days at
   random (1,000 seeds, the video's "random traders"); random direction on
   the exact rules' own days; every trade reversed.
5. **Holdout markets**: the exact rules on NAS100 and SPX500 M5.
"""

from __future__ import annotations

import argparse
import sys
import time as _time
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest_report import load_candles  # noqa: E402
from quant_lab.core.wfo import param_grid  # noqa: E402
from quant_lab.forex import overnight_breakout as OB  # noqa: E402
from quant_lab.research.lab_progress import LabProgress  # noqa: E402
from strategy_lab import Family, _label, analyse, ann_sharpe, grade  # noqa: E402

HERE = Path(__file__).resolve().parent
GRID = {"body": [0.2, 0.3, 0.4], "mult": [2.5, 3.4, 5.0], "trend": [20, 61, 120], "pos": [0.7, 0.82, 0.9],
        "sl": [0.5, 0.75, 1.0]}
EXACT = {"body": 0.3, "mult": 3.4, "trend": 61, "pos": 0.82, "sl": 0.75}
VIDEO_YEARS = {2020: 3.5, 2021: 9.0, 2022: 11.7, 2023: -17.9}
RISK = 0.005
N_RANDOM = 1000


def _f(x, d=3):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:+.{d}f}"


def daily(res: pd.DataFrame, take: np.ndarray, days: pd.DatetimeIndex, col: str = "r_net") -> pd.Series:
    ok = take & res["filled"].to_numpy()
    idx = pd.DatetimeIndex(res.index[ok]).tz_localize(None)
    s = pd.Series(res[col].to_numpy()[ok] * RISK, index=idx)
    return s.groupby(level=0).sum().reindex(days, fill_value=0.0)


def stats(res: pd.DataFrame, take: np.ndarray, days: pd.DatetimeIndex) -> dict:
    ok = take & res["filled"].to_numpy()
    r, rm = res["r_net"].to_numpy()[ok], res["r_mid"].to_numpy()[ok]
    n = int(ok.sum())
    sd = r.std(ddof=1) if n > 1 else np.nan
    return {"n": n, "setups": int(take.sum()), "r_net": float(r.mean()) if n else np.nan,
            "r_mid": float(np.nanmean(rm)) if n and np.isfinite(rm).any() else np.nan, "sum": float(r.sum()),
            "win": float((r > 0).mean()) if n else np.nan,
            "t": float(r.mean() / sd * np.sqrt(n)) if n > 1 and sd > 0 else np.nan,
            "sharpe": ann_sharpe(daily(res, take, days))}


def line(name: str, s: dict, years: float) -> str:
    return (f"{name}: {s['n']} trades ({s['n'] / years:.0f}/yr, {s['setups']} setups), R net {_f(s['r_net'])}, "
            f"R mid {_f(s['r_mid'])}, total {s['sum']:+.1f}R, win {s['win'] * 100 if s['n'] else 0:.0f}%, "
            f"t {_f(s['t'], 2)}, Sharpe {_f(s['sharpe'], 2)}")


def by_year(res: pd.DataFrame, take: np.ndarray) -> pd.DataFrame:
    ok = take & res["filled"].to_numpy()
    s = pd.Series(res["r_net"].to_numpy()[ok], index=pd.DatetimeIndex(res.index[ok]))
    g = s.groupby(s.index.year)
    return pd.DataFrame({"trades": g.size(), "R": g.sum(), "R/trade": g.mean()})


def run_gold(df: pd.DataFrame, rng, prog, n_random: int) -> List[str]:
    days = OB.build_days(df)
    t = days.table
    dates = pd.DatetimeIndex(t["date"]).tz_localize(None)
    cal = pd.bdate_range(dates[0], dates[-1])
    years = len(cal) / 261
    out = [f"== Gold XAU_USD M5 overnight-range breakout: {len(t)} days, {dates[0]:%Y-%m-%d} to {dates[-1]:%Y-%m-%d}"]
    cand = t["d"].to_numpy()
    sims: Dict[float, pd.DataFrame] = {}
    for sl in GRID["sl"]:
        prog.set_stage(f"simulating stop {sl} x range")
        sims[sl] = OB.simulate(df, days, cand, sl)
        prog.advance(1, f"stop {sl}")
    fam = Family("gold overnight breakout", "12 exact rules grid")
    st = {}
    for p in param_grid(GRID):
        m = OB.mask(days, p["body"], p["mult"], p["trend"], p["pos"])
        lab = _label(p)
        st[lab] = stats(sims[p["sl"]], m, cal)
        fam.trials[lab] = daily(sims[p["sl"]], m, cal)
        fam.trades_per_year[lab] = st[lab]["n"] / years
        fam.cost_per_year[lab] = 0.0
    prog.advance(1, "grid")
    analyse(fam)
    res = fam.result
    pos_net = sum(np.nan_to_num(s["r_net"]) > 0 for s in st.values())
    pos_mid = sum(np.nan_to_num(s["r_mid"]) > 0 for s in st.values())
    out += [f"grid ({len(st)} settings): WF Sharpe {res['wfo_sharpe']:.2f}, DSR {res['dsr']:.2f}, PBO {res['pbo']:.2f}, "
            f"blend {res['blend_sharpe']:.2f}, median {res['median_trial_sharpe']:.2f}, naive {res['naive_sharpe']:.2f}, "
            f"grade {grade(res)}",
            f"settings with R net > 0: {pos_net} of {len(st)} (at mid: {pos_mid})",
            "WF picks: " + "; ".join(f"{a:%Y-%m}..{b:%Y-%m} {p}" for a, b, p in res["picks"])]

    # the exact rules
    sim = sims[EXACT["sl"]]
    m = OB.mask(days, EXACT["body"], EXACT["mult"], EXACT["trend"], EXACT["pos"])
    ex = stats(sim, m, cal)
    out += ["", "-- exact rules (body 0.30, range < 3.4x, 61-day trend, position 0.82, stop 0.75 x range, 3R, lock +2R -> +1R)",
            "  " + line("exact rules", ex, years)]
    yr = by_year(sim, m)
    for y, row in yr.iterrows():
        v = VIDEO_YEARS.get(int(y))
        out.append(f"  {y}: {int(row.trades)} trades, {row.R:+.1f}R ({row['R/trade']:+.2f}/trade)"
                   + (f"   video: {v:+.1f}R" if v is not None else ""))
    dts = pd.DatetimeIndex(sim.index)
    early, late = m & (dts.year <= 2023), m & (dts.year >= 2024)
    out += ["  " + line("2019-2023 (not in his backtest)", stats(sim, early, cal), max(1e-9, (dts.year <= 2023).sum() / 261)),
            "  " + line("2024-2026 (his backtest years)", stats(sim, late, cal), max(1e-9, (dts.year >= 2024).sum() / 261))]

    # baselines
    prog.set_stage("baselines")
    allm = (cand != 0) & (t["W"].to_numpy() > 0)
    base = stats(sim, allm, cal)
    up = OB.simulate(df, days, np.ones(len(t), int), EXACT["sl"])
    dn = OB.simulate(df, days, -np.ones(len(t), int), EXACT["sl"])
    rev = OB.simulate(df, days, -cand, EXACT["sl"])
    prog.advance(1, "direction sims")
    rnet_ex = ex["r_net"]
    idx_all = np.flatnonzero(allm)
    rand_r, coin_r = [], []
    up_r, dn_r = up["r_net"].to_numpy(), dn["r_net"].to_numpy()
    up_f, dn_f = up["filled"].to_numpy(), dn["filled"].to_numpy()
    for _ in range(n_random):
        pick = rng.choice(idx_all, size=min(ex["setups"], len(idx_all)), replace=False)
        d = rng.choice([-1, 1], size=len(pick))
        r = np.where(d > 0, up_r[pick], dn_r[pick])
        f = np.where(d > 0, up_f[pick], dn_f[pick])
        rand_r.append(np.nanmean(r[f]) if f.any() else np.nan)
        pk = np.flatnonzero(m)
        d2 = rng.choice([-1, 1], size=len(pk))
        r2 = np.where(d2 > 0, up_r[pk], dn_r[pk])
        f2 = np.where(d2 > 0, up_f[pk], dn_f[pk])
        coin_r.append(np.nanmean(r2[f2]) if f2.any() else np.nan)
    rand_r, coin_r = np.array(rand_r), np.array(coin_r)
    out += ["", "-- baselines for the exact rules",
            "  " + line("every day, 06:00 candle direction, no filters", base, years),
            "  " + line("every trade reversed (other side of the range)", stats(rev, m, cal), years),
            f"  {n_random} random traders (random days + random direction, same count): mean R net "
            f"{np.nanmean(rand_r):+.3f}, 95th pct {np.nanpercentile(rand_r, 95):+.3f}; exact rules beat "
            f"{np.nanmean(rand_r < rnet_ex) * 100:.1f}%",
            f"  random direction on the exact rules' days ({n_random} seeds): mean R net {np.nanmean(coin_r):+.3f}; "
            f"exact rules beat {np.nanmean(coin_r < rnet_ex) * 100:.1f}%",
            "  " + line("longs only (exact rules)", stats(sim, m & (cand > 0), cal), years),
            "  " + line("shorts only (exact rules)", stats(sim, m & (cand < 0), cal), years)]
    # how sensitive: each exact number moved one step, others fixed
    out += ["", "-- one number moved at a time (R net per trade, trades)"]
    for k, vals in GRID.items():
        cells = []
        for v in vals:
            p = dict(EXACT, **{k: v})
            s = st[_label({kk: p[kk] for kk in GRID})]
            cells.append(f"{v}: {_f(s['r_net'])} ({s['n']})")
        out.append(f"  {k}: " + "; ".join(cells))
    out += ["", "per setting, best 15 by Sharpe:"]
    out += ["  " + line(lab, s, years) for lab, s in
            sorted(st.items(), key=lambda kv: -np.nan_to_num(kv[1]["sharpe"], nan=-9))[:15]]
    return out


def run_holdout(inst: str, data_dir: Path) -> List[str]:
    try:
        df = load_candles(inst, "M5", data_dir)
    except SystemExit as exc:
        return [f"  {inst}: skipped ({exc})"]
    days = OB.build_days(df)
    if days.table.empty:
        return [f"  {inst}: no usable days"]
    dates = pd.DatetimeIndex(days.table["date"]).tz_localize(None)
    cal = pd.bdate_range(dates[0], dates[-1])
    sim = OB.simulate(df, days, days.table["d"].to_numpy(), EXACT["sl"])
    m = OB.mask(days, EXACT["body"], EXACT["mult"], EXACT["trend"], EXACT["pos"])
    allm = days.table["d"].to_numpy() != 0
    y = len(cal) / 261
    return ["  " + line(f"{inst} exact rules", stats(sim, m, cal), y),
            "  " + line(f"{inst} every day, no filters", stats(sim, allm, cal), y)]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", default=str(HERE / "data" / "oanda"))
    ap.add_argument("--out", default=str(HERE / "reports" / "overnight.txt"))
    ap.add_argument("--idea", default="gold-overnight-breakout")
    ap.add_argument("--random", type=int, default=N_RANDOM)
    a = ap.parse_args(argv)
    t0 = _time.time()
    rng = np.random.default_rng(11)
    prog = LabProgress(a.idea, len(GRID["sl"]) + 4)
    prog.set_stage("loading gold M5")
    df = load_candles("XAU_USD", "M5", Path(a.data_dir))
    lines = run_gold(df, rng, prog, a.random)
    print(f"gold done ({_time.time() - t0:.0f}s)", file=sys.stderr)
    prog.set_stage("holdout markets")
    lines += ["", "-- holdout markets (same rules, same UTC times)"]
    for inst in ("NAS100_USD", "SPX500_USD"):
        lines += run_holdout(inst, Path(a.data_dir))
    prog.advance(1, "holdouts")
    prog.finish()
    text = "\n".join(lines)
    print(text)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text + "\n", encoding="utf-8")
    print(f"wrote {a.out} in {_time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
