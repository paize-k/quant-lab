#!/usr/bin/env python
"""Does the "green candle, big body, long upper wick, no lower wick -> buy,
close one hour later" EUR/USD pattern (tradebydata TikTok, citing
Orquin-Serrano 2020) have an edge?

    python candle_lab.py --idea adaptive-candle     # writes reports/candle.txt

Rules: quant_lab/forex/candle_pattern.py. Each candle's body and wicks are
ranked against the last 5 days (120 hourly bars).

1. **Discovery**: EUR/USD 1-hour bid/ask candles. 27 settings: "big"/"long"
   = top third / fifth / tenth, "almost none" = bottom third / fifth / tenth,
   hold 1 (the video), 2 or 4 hours. Walk-forward, deflated Sharpe, PBO.
2. **Baselines** for the video's own setting (top fifth, bottom fifth, 1
   hour) and for the walk-forward pick: random bars at the same New York
   hours (30 seeds), the same candles sold instead, and green big-body
   candles without the wick tests.
3. **Untouched pairs**: every setting on six other majors.

Returns are basis points of price per trade, 1x notional, costs = spread.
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
from quant_lab.forex import candle_pattern as C  # noqa: E402
from quant_lab.research.lab_progress import LabProgress  # noqa: E402
from strategy_lab import Family, analyse, ann_sharpe, grade  # noqa: E402

HERE = Path(__file__).resolve().parent
DISCOVERY = "EUR_USD"
HOLDOUTS = ["GBP_USD", "USD_JPY", "AUD_USD", "USD_CHF", "USD_CAD", "NZD_USD"]
SPEC = "big top 20%, no lower wick bottom 20%, hold 1h"
N_SEEDS = 30


def settings() -> List[tuple]:
    out = []
    for qh in (0.67, 0.8, 0.9):
        for ql in (0.33, 0.2, 0.1):
            for hold in (1, 2, 4):
                out.append((f"big top {round((1 - qh) * 100)}%, no lower wick bottom {round(ql * 100)}%, "
                            f"hold {hold}h", {"q_hi": qh, "q_lo": ql, "hold": hold}))
    return out


def run(df, p, side=1, wicks=True, rng=None):
    sig = C.signals(df, p["q_hi"], p["q_lo"], wicks=wicks)
    if rng is not None:
        sig = C.same_hour_random(df, sig, rng)
    return C.trades(df, sig, hold=p["hold"], side=side)


def daily(t: pd.DataFrame, cal: pd.DatetimeIndex, col="bps_net") -> pd.Series:
    idx = pd.DatetimeIndex(t.index).tz_convert(C.NY).tz_localize(None).normalize()
    return pd.Series(t[col].to_numpy() / 1e4, index=idx).groupby(level=0).sum().reindex(cal, fill_value=0.0)


def stats(t: pd.DataFrame, cal) -> dict:
    n = len(t)
    r = t["bps_net"]
    sd = r.std(ddof=1) if n > 1 else np.nan
    return {"n": n, "per_yr": n / (len(cal) / 261), "net": r.mean() if n else np.nan,
            "mid": t["bps_mid"].mean() if n else np.nan, "win": (r > 0).mean() if n else np.nan,
            "t": r.mean() / sd * np.sqrt(n) if n > 1 and sd > 0 else np.nan, "sharpe": ann_sharpe(daily(t, cal))}


def fmt(name, s):
    return (f"{name}: {s['n']} trades ({s['per_yr']:.0f}/yr), bps mid {s['mid']:+.2f}, bps net {s['net']:+.2f}, "
            f"win {s['win'] * 100:.0f}%, t {s['t']:+.2f}, Sharpe {s['sharpe']:+.2f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(HERE / "data" / "oanda"))
    ap.add_argument("--out", default=str(HERE / "reports" / "candle.txt"))
    ap.add_argument("--idea", default="adaptive-candle")
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--synthetic-days", type=int, default=0, help="random-walk check instead of real data")
    a = ap.parse_args(argv)
    dd = Path(a.data_dir)
    sets = settings()

    def load(i):
        if a.synthetic_days:
            return load_candles(i, "H1", dd, synthetic_days=a.synthetic_days)
        return load_candles(i, "H1", dd) if (dd / f"{i}_H1.csv").exists() else None

    def cal_of(df):
        i = df.index.tz_convert(C.NY).tz_localize(None).normalize()
        return pd.bdate_range(i[0], i[-1])

    df = load(DISCOVERY)
    if df is None:
        raise SystemExit("no EUR_USD H1 data")
    hold = {i: d for i in HOLDOUTS if (d := load(i)) is not None}
    prog = LabProgress(a.idea, len(sets) * (1 + len(hold)) + 2 * (a.seeds + 3))
    cal = cal_of(df)
    out = [f"== Adaptive candle pattern on {DISCOVERY} H1, {cal[0]:%Y-%m-%d} to {cal[-1]:%Y-%m-%d}"]
    fam = Family("adaptive candle", "green big body long upper wick grid")
    st, tr = {}, {}
    for lab, p in sets:
        tr[lab] = run(df, p)
        st[lab] = stats(tr[lab], cal)
        fam.trials[lab] = daily(tr[lab], cal)
        fam.trades_per_year[lab] = st[lab]["per_yr"]
        fam.cost_per_year[lab] = 0.0
        prog.advance(1, lab)
    analyse(fam)
    r = fam.result
    frozen = r["picks"][-1][2]
    out += [f"discovery: WF Sharpe {r['wfo_sharpe']:.2f}, DSR {r['dsr']:.2f}, PBO {r['pbo']:.2f}, "
            f"blend {r['blend_sharpe']:.2f}, median {r['median_trial_sharpe']:.2f}, naive {r['naive_sharpe']:.2f}, "
            f"grade {grade(r)}",
            f"settings with bps net > 0: {sum(np.nan_to_num(s['net']) > 0 for s in st.values())} of {len(st)} "
            f"(at mid: {sum(np.nan_to_num(s['mid']) > 0 for s in st.values())})"]
    rng = np.random.default_rng(7)
    for name in dict.fromkeys([SPEC, frozen]):
        p = dict(sets)[name]
        s = st[name]
        t = tr[name]
        yr = t["bps_net"].groupby(t.index.year)
        out += ["", ("video's rule" if name == SPEC else "walk-forward pick") + ": " + fmt(name, s),
                "  by year (bps summed, net; 1 lot EUR/USD ~ $1 per bps at 1.0, so x ~1.1): "
                + ", ".join(f"{y} {v.sum():+.0f} ({len(v)})" for y, v in yr),
                f"  years positive: {sum(v.sum() > 0 for _, v in yr)} of {yr.ngroups}",
                f"  average spread paid: {s['mid'] - s['net']:.2f} bps"]
        rs = []
        for k in range(a.seeds):
            rs.append(stats(run(df, p, rng=rng), cal))
            prog.advance(1, f"random {k}")
        out += ["  " + fmt("sold instead", stats(run(df, p, side=-1), cal)),
                "  " + fmt("green big body, no wick tests", stats(run(df, p, wicks=False), cal)),
                f"  random bars at the same NY hours ({a.seeds} seeds): bps mid {np.nanmean([x['mid'] for x in rs]):+.2f}, "
                f"net {np.nanmean([x['net'] for x in rs]):+.2f}, Sharpe {np.mean([x['sharpe'] for x in rs]):+.2f}; "
                f"pattern beats {np.mean([x['sharpe'] < s['sharpe'] for x in rs]) * 100:.0f}%"]
        prog.advance(3, "baselines")
    out.append("")
    out += [f"{i}: no H1 data, skipped" for i in HOLDOUTS if i not in hold]
    for i, d in hold.items():
        hc = cal_of(d)
        hs = {}
        for lab, p in sets:
            hs[lab] = stats(run(d, p), hc)
            prog.advance(1, f"{i} {lab}")
        out.append(f"{i}: " + fmt("video's rule", hs[SPEC]) + f"; pick {hs[frozen]['net']:+.2f} bps net; "
                   f"{sum(np.nan_to_num(x['net']) > 0 for x in hs.values())}/{len(hs)} settings net > 0, "
                   f"mean bps mid {np.nanmean([x['mid'] for x in hs.values()]):+.2f}")
    prog.finish()
    out += ["", "-- every setting (EUR/USD): Sharpe, bps mid, bps net, trades/yr"]
    for lab in sorted(st, key=lambda k: -np.nan_to_num(st[k]["sharpe"], nan=-9)):
        s = st[lab]
        out.append(f"  {lab}: {s['sharpe']:+.2f} {s['mid']:+.2f} {s['net']:+.2f} {s['per_yr']:.0f}")
    text = "\n".join(out)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
