#!/usr/bin/env python
"""Does quarterly theory (Q2 manipulation, Q3 distribution, "Q3 + Q3"
alignment) have an edge on index CFDs and gold?

    python quarters_lab.py --idea quarter-sequence     # writes reports/quarters.txt

Rules: quant_lab/forex/quarters.py (the chronoscrt "quarter sequence / ICT
enigma" TikTok gives no rules, so this is the standard reading of Daye's
quarterly theory).

1. **Discovery set**: Nasdaq 100 + S&P 500 CFDs, 5-minute bid/ask candles,
   8 years. 24 settings: day cycle (6-hour quarters) or session cycle (90-min
   quarters) x no alignment / parent in Q3 / parent in Q3 and pointing the
   same way x exit at the end of Q3 or Q4 x no target or 2R. Walk-forward,
   deflated Sharpe, PBO, median, blend.
2. **Baselines** for the setting walk-forward picks last: the same rules on
   clocks shifted by 30-330 minutes (do the official times matter?), random
   direction at the same moments (30 seeds), the opposite direction
   (manipulation continues), and longs only.
3. **Untouched instruments**: every setting on the Dow, the DAX and gold.

Risk 0.5% of equity per trade per instrument. Costs are the bid/ask spread.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest_report import load_candles  # noqa: E402
from quant_lab.forex import quarters as Q  # noqa: E402
from quant_lab.research.lab_progress import LabProgress  # noqa: E402
from strategy_lab import Family, analyse, ann_sharpe, grade  # noqa: E402

HERE = Path(__file__).resolve().parent
RISK = 0.005
DISCOVERY = ["NAS100_USD", "SPX500_USD"]
HOLDOUTS = ["US30_USD", "DE30_EUR", "XAU_USD"]
SHIFTS = list(range(30, 360, 30))
N_SEEDS = 30


def settings() -> List[tuple]:
    out = []
    for level in ("day", "session"):
        for align in ("none", "q3", "q3dir"):
            for ex in ("q3", "q4"):
                for rr in (None, 2.0):
                    out.append((f"{level}, align={align}, exit={ex}, target={'2R' if rr else 'none'}",
                                {"level": level, "align": align, "exit": ex, "rr": rr}))
    return out


def run(df: pd.DataFrame, p: dict, shift: int = 0, flip=None, rng=None) -> pd.DataFrame:
    st = Q.setups(df, p["level"], p["align"], p["exit"], shift=shift)
    if rng is not None:
        flip = rng.choice([-1, 1], size=len(st))
    elif flip == "long":
        flip = st["side"].to_numpy()
    elif flip == "fade":
        flip = -np.ones(len(st), int)
    return Q.simulate(df, st, rr=p["rr"], flip=flip).dropna()


def daily(trades: Dict[str, pd.DataFrame], cal: pd.DatetimeIndex, col: str = "r_net") -> pd.Series:
    parts = []
    for t in trades.values():
        idx = pd.DatetimeIndex(t.index).tz_convert(Q.NY).tz_localize(None).normalize()
        parts.append(pd.Series(t[col].to_numpy() * RISK, index=idx))
    s = pd.concat(parts) if parts else pd.Series(dtype=float)
    return s.groupby(level=0).sum().reindex(cal, fill_value=0.0)


def stats(trades: Dict[str, pd.DataFrame], cal: pd.DatetimeIndex) -> dict:
    r = pd.concat([t["r_net"] for t in trades.values()]) if trades else pd.Series(dtype=float)
    m = pd.concat([t["r_mid"] for t in trades.values()]) if trades else pd.Series(dtype=float)
    yrs = len(cal) / 261
    n = len(r)
    sd = r.std(ddof=1) if n > 1 else np.nan
    return {"n": n, "per_yr": n / yrs, "r_net": r.mean() if n else np.nan, "r_mid": m.mean() if n else np.nan,
            "win": (r > 0).mean() if n else np.nan, "t": r.mean() / sd * np.sqrt(n) if n > 1 and sd > 0 else np.nan,
            "sharpe": ann_sharpe(daily(trades, cal))}


def fmt(name: str, s: dict) -> str:
    return (f"{name}: {s['n']} trades ({s['per_yr']:.0f}/yr), R mid {s['r_mid']:+.3f}, R net {s['r_net']:+.3f}, "
            f"win {s['win'] * 100:.0f}%, t {s['t']:+.2f}, Sharpe {s['sharpe']:+.2f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(HERE / "data" / "oanda"))
    ap.add_argument("--out", default=str(HERE / "reports" / "quarters.txt"))
    ap.add_argument("--idea", default="quarter-sequence")
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    a = ap.parse_args(argv)
    data_dir = Path(a.data_dir)
    sets = settings()
    have = {i: load_candles(i, "M5", data_dir) for i in DISCOVERY + HOLDOUTS if (data_dir / f"{i}_M5.csv").exists()}
    disc = {i: have[i] for i in DISCOVERY if i in have}
    if not disc:
        raise SystemExit("no discovery data")
    prog = LabProgress(a.idea, len(sets) * (len(disc) + len(have) - len(disc)) + len(disc) * (len(SHIFTS) + a.seeds + 2))

    def cal_of(dfs):
        lo = min(d.index[0] for d in dfs.values()).tz_convert(Q.NY).tz_localize(None).normalize()
        hi = max(d.index[-1] for d in dfs.values()).tz_convert(Q.NY).tz_localize(None).normalize()
        return pd.bdate_range(lo, hi)

    cal = cal_of(disc)
    out = [f"== Quarterly theory on {', '.join(disc)} M5, {cal[0]:%Y-%m-%d} to {cal[-1]:%Y-%m-%d}"]
    fam = Family("quarter sequence", "quarterly theory grid")
    st, trades_by = {}, {}
    for lab, p in sets:
        tr = {i: run(df, p) for i, df in disc.items()}
        prog.advance(len(disc), lab)
        trades_by[lab] = tr
        st[lab] = stats(tr, cal)
        fam.trials[lab] = daily(tr, cal)
        fam.trades_per_year[lab] = st[lab]["per_yr"]
        fam.cost_per_year[lab] = 0.0
    analyse(fam)
    r = fam.result
    frozen = r["picks"][-1][2]
    p = dict(sets)[frozen]
    pos_net = sum(np.nan_to_num(s["r_net"]) > 0 for s in st.values())
    pos_mid = sum(np.nan_to_num(s["r_mid"]) > 0 for s in st.values())
    out += [f"discovery: WF Sharpe {r['wfo_sharpe']:.2f}, DSR {r['dsr']:.2f}, PBO {r['pbo']:.2f}, "
            f"blend {r['blend_sharpe']:.2f}, median {r['median_trial_sharpe']:.2f}, naive {r['naive_sharpe']:.2f}, "
            f"grade {grade(r)}",
            f"settings with R net > 0: {pos_net} of {len(st)} (at mid: {pos_mid})",
            "frozen: " + fmt(frozen, st[frozen])]
    yr = {}
    for t in trades_by[frozen].values():
        for y, v in t["r_net"].groupby(t.index.year).sum().items():
            yr[y] = yr.get(y, 0.0) + v
    out.append("frozen by year (R): " + ", ".join(f"{y} {v:+.1f}" for y, v in sorted(yr.items())))

    # baselines
    sh = []
    for s in SHIFTS:
        tr = {i: run(df, p, shift=s) for i, df in disc.items()}
        sh.append((s, stats(tr, cal)))
        prog.advance(len(disc), f"shift {s}")
    rng = np.random.default_rng(7)
    coin = []
    for k in range(a.seeds):
        tr = {i: run(df, p, rng=rng) for i, df in disc.items()}
        coin.append(stats(tr, cal))
        prog.advance(len(disc), f"coin {k}")
    fade = stats({i: run(df, p, flip="fade") for i, df in disc.items()}, cal)
    long_ = stats({i: run(df, p, flip="long") for i, df in disc.items()}, cal)
    prog.advance(2 * len(disc), "fade/long")
    real = st[frozen]
    shs = np.array([x["sharpe"] for _, x in sh])
    out += ["", "-- baselines for the frozen setting",
            "shifted clocks: " + ", ".join(f"{s}m R mid {x['r_mid']:+.3f} Sharpe {x['sharpe']:+.2f}" for s, x in sh),
            f"official clock beats {np.mean(shs < real['sharpe']) * 100:.0f}% of shifted clocks "
            f"(shifted mean R mid {np.nanmean([x['r_mid'] for _, x in sh]):+.3f}, R net {np.nanmean([x['r_net'] for _, x in sh]):+.3f})",
            f"random direction ({a.seeds} seeds): mean Sharpe {np.mean([c['sharpe'] for c in coin]):+.2f}, "
            f"R mid {np.nanmean([c['r_mid'] for c in coin]):+.3f}, beat {np.mean([c['sharpe'] < real['sharpe'] for c in coin]) * 100:.0f}%",
            fmt("manipulation continues (opposite side)", fade),
            fmt("longs only (same moments, always long)", long_)]

    # holdouts
    out.append("")
    for i in HOLDOUTS:
        if i not in have:
            out.append(f"{i}: no data, skipped")
            continue
        hc = cal_of({i: have[i]})
        hs = {}
        for lab, q in sets:
            hs[lab] = stats({i: run(have[i], q)}, hc)
            prog.advance(1, f"{i} {lab}")
        npos = sum(np.nan_to_num(x["r_net"]) > 0 for x in hs.values())
        out.append(fmt(f"{i} frozen", hs[frozen]) + f"; {npos}/{len(hs)} settings R net > 0, "
                   f"mean R mid {np.nanmean([x['r_mid'] for x in hs.values()]):+.3f}")
    prog.finish()

    out += ["", "-- every setting (discovery): Sharpe, R mid, R net, trades/yr"]
    for lab in sorted(st, key=lambda k: -np.nan_to_num(st[k]["sharpe"], nan=-9)):
        s = st[lab]
        out.append(f"  {lab}: {s['sharpe']:+.2f} {s['r_mid']:+.3f} {s['r_net']:+.3f} {s['per_yr']:.0f}")
    text = "\n".join(out)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
