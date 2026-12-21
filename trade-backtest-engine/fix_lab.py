#!/usr/bin/env python
"""The dollar around the FX fixes (Krohn, Mueller & Whelan, J. Finance 2024;
kovaalpha TikTok "Day 17", 21 Dec 2026).

    python fix_lab.py --idea fx-fix-flow      # writes reports/fx_fix_flow.txt

Rules: quant_lab/forex/fix_flow.py. Data: OANDA H1 bid/ask, 10 years.

1. **Grid** on the six USD majors (EUR, GBP, AUD, CAD, CHF, JPY; equal
   weight): morning leg long USD from 06/07/08:00 to 13/14:00 London (the ECB
   fix is 13:15), evening leg short USD from 16/17:00 to 21/22:00 London;
   morning only (6), evening only (4) or both (24) = 34 settings.
   Walk-forward, deflated Sharpe, PBO.
2. **Baselines** for the last walk-forward pick: reversed rule, random
   direction on the same days and hours (30 seeds), and random clock times
   with the same window lengths (30 draws).
3. **Holdouts**, pick frozen: before vs after the paper went public (SSRN,
   2022), crosses with no dollar leg (EUR_GBP, EUR_JPY, EUR_CHF; the paper's
   story says these should show nothing), and EUR_USD on M15 with the exact
   13:15 ECB time (2 years).

Returns are bps of price per trade, 1x notional; costs are the quoted
bid/ask at entry and exit. No financing (every trade closes before 17:00 NY).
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
from quant_lab.forex import fix_flow as F  # noqa: E402
from quant_lab.research.lab_progress import LabProgress  # noqa: E402
from strategy_lab import Family, analyse, ann_sharpe, grade  # noqa: E402

HERE = Path(__file__).resolve().parent
DISCOVERY = ["EUR_USD", "GBP_USD", "AUD_USD", "USD_CAD", "USD_CHF", "USD_JPY"]
CROSSES = ["EUR_GBP", "EUR_JPY", "EUR_CHF"]
N_SEEDS = 30
H = 60


def settings() -> List[tuple]:
    morn = [(s * H, e * H) for s in (6, 7, 8) for e in (13, 14)]
    eve = [(s * H, e * H) for s in (16, 17) for e in (21, 22)]
    nm = lambda w: f"{w[0] // H:02d}-{w[1] // H:02d}"  # noqa: E731
    out = [(f"morning {nm(m)}", {"morning": m, "evening": None}) for m in morn]
    out += [(f"evening {nm(e)}", {"morning": None, "evening": e}) for e in eve]
    out += [(f"both {nm(m)} + {nm(e)}", {"morning": m, "evening": e}) for m in morn for e in eve]
    return out


def run(df, inst, p, mode="rule", rng=None) -> pd.DataFrame:
    return F.legs_trades(df, inst, p["morning"], p["evening"], mode, rng)


def daily(ts: List[pd.DataFrame], cal) -> pd.Series:
    s = [pd.Series(t["bps_net"].to_numpy(dtype=float) / 1e4, index=t.index).groupby(level=0).sum()
         .reindex(cal, fill_value=0.0) for t in ts]
    return sum(s) / len(s)


def stats(ts: List[pd.DataFrame], cal) -> dict:
    t = pd.concat(ts)
    n, r = len(t), t["bps_net"].astype(float)
    sd = r.std(ddof=1) if n > 1 else np.nan
    return {"n": n, "per_yr": n / (len(cal) / 261), "net": r.mean() if n else np.nan,
            "mid": t["bps_mid"].astype(float).mean() if n else np.nan, "win": (r > 0).mean() if n else np.nan,
            "t": r.mean() / sd * np.sqrt(n) if n > 1 and sd > 0 else np.nan,
            "sharpe": ann_sharpe(daily(ts, cal))}


def fmt(name, s):
    return (f"{name}: {s['n']} trades ({s['per_yr']:.0f}/yr), bps mid {s['mid']:+.2f}, bps net {s['net']:+.2f}, "
            f"win {s['win'] * 100:.0f}%, t {s['t']:+.2f}, Sharpe {s['sharpe']:+.2f}")


def bdays(df) -> pd.DatetimeIndex:
    t = df.index.tz_convert(F.LONDON).tz_localize(None).normalize()
    return pd.bdate_range(t[0], t[-1])


def random_clock(p, rng):
    """Same window lengths, random whole-hour start times (inside one day)."""
    q = {}
    for k in ("morning", "evening"):
        w = p[k]
        if w:
            ln = w[1] - w[0]
            s = int(rng.integers(0, (24 * H - ln) // H + 1)) * H
            q[k] = (s, s + ln)
        else:
            q[k] = None
    return q


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(HERE / "data" / "oanda"))
    ap.add_argument("--out", default=str(HERE / "reports" / "fx_fix_flow.txt"))
    ap.add_argument("--idea", default="fx-fix-flow")
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--synthetic-days", type=int, default=0, help="random-walk check instead of real data")
    a = ap.parse_args(argv)
    dd = Path(a.data_dir)
    if a.synthetic_days:   # independent random walks, 2016 on, one seed per pair
        from datetime import date
        from quant_lab.forex.config import get_pair
        from quant_lab.forex.data import add_modeled_spread
        from quant_lab.forex.data.synthetic import synthetic_fx
        data = {i: add_modeled_spread(synthetic_fx(get_pair(i), start=date(2016, 12, 5), days=a.synthetic_days,
                                                   bar_minutes=60, seed=k + 1), get_pair(i))
                for k, i in enumerate(DISCOVERY)}
    else:
        data: Dict[str, pd.DataFrame] = {i: load_candles(i, "H1", dd) for i in DISCOVERY}
    cal = bdays(data[DISCOVERY[0]])
    sets = settings()
    prog = LabProgress(a.idea, len(sets) + 3 * a.seeds)
    out = [f"== The dollar around the FX fixes, H1, {cal[0]:%Y-%m-%d} to {cal[-1]:%Y-%m-%d}"
           + (" (RANDOM WALK)" if a.synthetic_days else "")]
    fam = Family("FX fix flow", "FX fix flow")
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
    out += [f"grid ({len(sets)} settings, {' + '.join(DISCOVERY)}): WF Sharpe {r['wfo_sharpe']:.2f}, "
            f"DSR {r['dsr']:.2f}, PBO {r['pbo']:.2f}, blend {r['blend_sharpe']:.2f}, "
            f"median {r['median_trial_sharpe']:.2f}, naive {r['naive_sharpe']:.2f}, grade {grade(r)}",
            f"settings with bps net > 0: {sum(np.nan_to_num(s['net']) > 0 for s in st.values())} of {len(st)} "
            f"(at mid: {sum(np.nan_to_num(s['mid']) > 0 for s in st.values())})",
            "walk-forward picks (last 4): " + "; ".join(f"{x:%Y-%m}: {c}" for x, _, c in r["picks"][-4:]),
            "frozen (last pick): " + fmt(frozen, st[frozen])]
    t = pd.concat(tr[frozen])
    out.append("  by year (bps net per trade): " + ", ".join(
        f"{y} {v.mean():+.2f}" for y, v in t["bps_net"].groupby(t.index.year)))
    out.append("  by year (bps mid per trade): " + ", ".join(
        f"{y} {v.mean():+.2f}" for y, v in t["bps_mid"].groupby(t.index.year)))
    for i, x in zip(DISCOVERY, tr[frozen]):
        out.append("  " + fmt(i, stats([x], cal)))
    out.append("  " + fmt("reversed rule", stats([run(data[i], i, p, "reverse") for i in DISCOVERY], cal)))
    rng = np.random.default_rng(7)
    rs, rc = [], []
    for k in range(a.seeds):
        rs.append(stats([run(data[i], i, p, "coin", rng) for i in DISCOVERY], cal))
        prog.advance(1, f"random direction {k}")
    for k in range(a.seeds):
        q = random_clock(p, rng)
        rc.append(stats([run(data[i], i, q) for i in DISCOVERY], cal))
        prog.advance(1, f"random clock {k}")
    me = st[frozen]["sharpe"]
    for name, xs in (("random direction, same days and hours", rs), ("random clock times, same lengths", rc)):
        out.append(f"  {name} ({len(xs)}): bps mid {np.nanmean([x['mid'] for x in xs]):+.2f}, net "
                   f"{np.nanmean([x['net'] for x in xs]):+.2f}, Sharpe {np.nanmean([x['sharpe'] for x in xs]):+.2f}; "
                   f"rule beats {np.mean([x['sharpe'] < me for x in xs]) * 100:.0f}%")
    # In-sample check of the paper's headline rule on EUR_USD alone.
    paper = {"morning": (7 * H, 13 * H), "evening": (16 * H, 22 * H)}
    out.append("  " + fmt("paper rule 07-13 + 16-22 on EUR_USD", stats([run(data["EUR_USD"], "EUR_USD", paper)], cal)))
    out.append("  " + fmt("paper rule on all six", stats([run(data[i], i, paper) for i in DISCOVERY], cal)))
    out.append("  holdouts, pick frozen:")
    pre = [x[x.index < "2022-01-01"] for x in tr[frozen]]
    post = [x[x.index >= "2022-01-01"] for x in tr[frozen]]
    for name, part, c in (("before 2022", pre, cal[cal < "2022-01-01"]),
                          ("2022 onwards (paper public)", post, cal[cal >= "2022-01-01"])):
        if len(c):
            out.append("    " + fmt(name, stats(part, c)))
    if not a.synthetic_days:
        for i in CROSSES:
            try:
                d = load_candles(i, "H1", dd)
            except SystemExit as e:
                out.append(f"    {i}: {e}")
                continue
            out.append("    " + fmt(f"{i} (no dollar leg; long base in morning)", stats([run(d, i, p)], bdays(d))))
        try:
            m15 = load_candles("EUR_USD", "M15", dd)
            q = dict(p)
            if q["morning"]:
                q["morning"] = (q["morning"][0], 13 * H + 15)
            out.append("    " + fmt(f"EUR_USD M15, ECB leg ends 13:15 ({m15.index[0]:%Y-%m} on)",
                                    stats([run(m15, "EUR_USD", q)], bdays(m15))))
            out.append("    " + fmt("EUR_USD M15, same hours as H1", stats([run(m15, "EUR_USD", p)], bdays(m15))))
        except SystemExit as e:
            out.append(f"    EUR_USD M15: {e}")
    out.append("-- every setting: Sharpe, bps mid, bps net, trades/yr")
    for lab in sorted(st, key=lambda k: -np.nan_to_num(st[k]["sharpe"], nan=-9)):
        s = st[lab]
        out.append(f"  {lab}: {s['sharpe']:+.2f} {s['mid']:+.2f} {s['net']:+.2f} {s['per_yr']:.0f}")
    prog.finish()
    text = "\n".join(out)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
