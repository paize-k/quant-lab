#!/usr/bin/env python
"""Market intraday momentum and the overnight-gap fade on index CFDs, from
the research shortlist (Gao, Han, Li & Zhou 2018; Baltussen et al. 2021;
Lou, Polk & Skouras 2019).

    python intraday_lab.py --idea intraday-momentum   # writes reports/intraday_momentum.txt

Rules: quant_lab/forex/intraday_mom.py. Data: OANDA 5-minute bid/ask bars.

1. **Momentum grid** on NAS100 + SPX500 (discovery, equal weight): signal
   first / penult / both / sum x first window 30 or 60 minutes x |r_first|
   filter off or >= 1x its 60-day median (16 settings), trading the last 30
   minutes of the cash session. Walk-forward, deflated Sharpe, PBO.
2. **Gap-fade grid** on the same two: enter 5 or 30 minutes after the cash
   open against the overnight gap, hold 30, 60 or to the close, gap filter
   off or >= 1x median (12 settings).
3. **Baselines** for each walk-forward pick: random direction on the same
   days (30 seeds), always long in the same window, the reversed rule, by year.
4. **Holdouts** with the pick frozen: US30 and DE30 (Xetra hours).

Returns are basis points of price per trade, 1x notional; costs are the
quoted bid/ask at entry and exit. No overnight financing (all trades close
the same day).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Callable, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest_report import load_candles  # noqa: E402
from quant_lab.forex import intraday_mom as M  # noqa: E402
from quant_lab.research.lab_progress import LabProgress  # noqa: E402
from strategy_lab import Family, analyse, ann_sharpe, grade  # noqa: E402

HERE = Path(__file__).resolve().parent
DISCOVERY = ["NAS100_USD", "SPX500_USD"]
HOLDOUT = ["US30_USD", "DE30_EUR"]
N_SEEDS = 30


def mom_settings() -> List[tuple]:
    out = []
    for sig in ("first", "penult", "both", "sum"):
        for first in (30, 60):
            for f in (0.0, 1.0):
                out.append((f"momentum {sig}, first {first}m, filter {f:g}",
                            {"kind": "mom", "signal": sig, "first": first, "min_abs": f}))
    return out


def gap_settings() -> List[tuple]:
    out = []
    for d in (5, 30):
        for h in (30, 60, 600):
            for f in (0.0, 1.0):
                hn = "close" if h == 600 else f"{h}m"
                out.append((f"gap fade, enter +{d}m, hold {hn}, filter {f:g}",
                            {"kind": "gap", "delay": d, "hold": h, "min_abs": f}))
    return out


def run(df, inst, p, mode=None, rng=None) -> pd.DataFrame:
    if p["kind"] == "mom":
        return M.momentum(df, inst, first=p["first"], signal=p["signal"], min_abs=p["min_abs"],
                          mode=mode or "follow", rng=rng)
    return M.gap_fade(df, inst, delay=p["delay"], hold=p["hold"], min_abs=p["min_abs"],
                      mode=mode or "fade", rng=rng)


def daily(ts: List[pd.DataFrame], cal) -> pd.Series:
    """Equal weight across instruments: mean of each one's daily return."""
    s = [pd.Series(t["bps_net"].to_numpy() / 1e4, index=t.index).groupby(level=0).sum().reindex(cal, fill_value=0.0)
         for t in ts]
    return sum(s) / len(s)


def stats(ts: List[pd.DataFrame], cal) -> dict:
    t = pd.concat(ts)
    n, r = len(t), t["bps_net"]
    sd = r.std(ddof=1) if n > 1 else np.nan
    return {"n": n, "per_yr": n / (len(cal) / 261), "net": r.mean() if n else np.nan,
            "mid": t["bps_mid"].mean() if n else np.nan, "win": (r > 0).mean() if n else np.nan,
            "t": r.mean() / sd * np.sqrt(n) if n > 1 and sd > 0 else np.nan,
            "sharpe": ann_sharpe(daily(ts, cal))}


def fmt(name, s):
    return (f"{name}: {s['n']} trades ({s['per_yr']:.0f}/yr), bps mid {s['mid']:+.2f}, bps net {s['net']:+.2f}, "
            f"win {s['win'] * 100:.0f}%, t {s['t']:+.2f}, Sharpe {s['sharpe']:+.2f}")


def family(title, sets, data, cal, prog, seeds, out):
    fam = Family(title, title)
    st, tr = {}, {}
    for lab, p in sets:
        tr[lab] = [run(data[i], i, p) for i in DISCOVERY]
        st[lab] = stats(tr[lab], cal)
        fam.trials[lab] = daily(tr[lab], cal)
        fam.trades_per_year[lab] = st[lab]["per_yr"]
        fam.cost_per_year[lab] = 0.0
        prog.advance(1, lab)
    analyse(fam)
    r = fam.result
    frozen = r["picks"][-1][2]
    p = dict(sets)[frozen]
    out += ["", f"== {title} (discovery {' + '.join(DISCOVERY)})",
            f"grid ({len(sets)} settings): WF Sharpe {r['wfo_sharpe']:.2f}, DSR {r['dsr']:.2f}, PBO {r['pbo']:.2f}, "
            f"blend {r['blend_sharpe']:.2f}, median {r['median_trial_sharpe']:.2f}, naive {r['naive_sharpe']:.2f}, "
            f"grade {grade(r)}",
            f"settings with bps net > 0: {sum(np.nan_to_num(s['net']) > 0 for s in st.values())} of {len(st)} "
            f"(at mid: {sum(np.nan_to_num(s['mid']) > 0 for s in st.values())})",
            "walk-forward picks (last 4): " + "; ".join(f"{a_:%Y-%m}: {c}" for a_, b, c in r["picks"][-4:]),
            "frozen (last pick): " + fmt(frozen, st[frozen])]
    t = pd.concat(tr[frozen])
    out.append("  by year (bps net summed): " + ", ".join(
        f"{y} {v.sum():+.0f} ({len(v)})" for y, v in t["bps_net"].groupby(t.index.year)))
    for i, x in zip(DISCOVERY, tr[frozen]):
        out.append("  " + fmt(i, stats([x], cal)))
    rev = "fade" if p["kind"] == "mom" else "follow"
    out.append("  " + fmt("reversed rule", stats([run(data[i], i, p, rev) for i in DISCOVERY], cal)))
    out.append("  " + fmt("always long, same days and window", stats([run(data[i], i, p, "long") for i in DISCOVERY], cal)))
    rng = np.random.default_rng(11)
    rs = []
    for k in range(seeds):
        rs.append(stats([run(data[i], i, p, "coin", rng) for i in DISCOVERY], cal))
        prog.advance(1, f"random {k}")
    out.append(f"  random direction, same days and window ({seeds} seeds): bps mid "
               f"{np.nanmean([x['mid'] for x in rs]):+.2f}, net {np.nanmean([x['net'] for x in rs]):+.2f}, Sharpe "
               f"{np.mean([x['sharpe'] for x in rs]):+.2f}; rule beats {np.mean([x['sharpe'] < st[frozen]['sharpe'] for x in rs]) * 100:.0f}%")
    out.append("  holdouts, pick frozen:")
    for i in HOLDOUT:
        if i not in data:
            out.append(f"    {i}: no data")
            continue
        hcal = pd.bdate_range(data[i].index[0].tz_localize(None).normalize(), data[i].index[-1].tz_localize(None).normalize())
        out.append("    " + fmt(i, stats([run(data[i], i, p)], hcal)))
        out.append("    " + fmt(f"{i} always long", stats([run(data[i], i, p, "long")], hcal)))
    out.append("-- every setting: Sharpe, bps mid, bps net, trades/yr")
    for lab in sorted(st, key=lambda k: -np.nan_to_num(st[k]["sharpe"], nan=-9)):
        s = st[lab]
        out.append(f"  {lab}: {s['sharpe']:+.2f} {s['mid']:+.2f} {s['net']:+.2f} {s['per_yr']:.0f}")
    return fam


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(HERE / "data" / "oanda"))
    ap.add_argument("--out", default=str(HERE / "reports" / "intraday_momentum.txt"))
    ap.add_argument("--idea", default="intraday-momentum")
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    a = ap.parse_args(argv)
    data: Dict[str, pd.DataFrame] = {}
    for i in DISCOVERY + HOLDOUT:
        try:
            data[i] = load_candles(i, "M5", Path(a.data_dir))
        except SystemExit as e:
            if i in DISCOVERY:
                raise
            print(e)
    d0 = max(data[i].index[0] for i in DISCOVERY).tz_localize(None).normalize()
    d1 = min(data[i].index[-1] for i in DISCOVERY).tz_localize(None).normalize()
    cal = pd.bdate_range(d0, d1)
    ms, gs = mom_settings(), gap_settings()
    prog = LabProgress(a.idea, len(ms) + len(gs) + 2 * a.seeds)
    out = [f"== Intraday index momentum and gap fade, M5, {d0:%Y-%m-%d} to {d1:%Y-%m-%d}"]
    for i, df in data.items():
        s = M.SESSIONS[i]
        out.append(f"  {i}: {df.index[0]:%Y-%m-%d} to {df.index[-1]:%Y-%m-%d}, cash {s[1] // 60:02d}:{s[1] % 60:02d}-"
                   f"{s[2] // 60:02d}:{s[2] % 60:02d} {s[0]}")
    family("Last-half-hour momentum", ms, data, cal, prog, a.seeds, out)
    family("Overnight gap fade", gs, data, cal, prog, a.seeds, out)
    prog.finish()
    text = "\n".join(out)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
