#!/usr/bin/env python
"""Does trading gold around US news (CPI, jobs, PCE, FOMC) have an edge,
within Alpha Capital's "no open or close within 5 minutes of news" rule?

    python news_lab.py --idea gold-news      # writes reports/gold_news.txt

Rules: quant_lab/forex/news_gold.py. Release times:
src/quant_lab/forex/data/us_news_events.csv (CPI, NFP, PCE at 08:30 New
York, FOMC at 14:00).

1. **Grid** on XAU/USD 1-minute bid/ask bars: events all / 08:30 only / FOMC
   only x first move over 1 or 5 minutes x entry 5 or 15 minutes after the
   release x follow or fade x hold 15, 60 or 240 minutes (72 settings).
   Walk-forward, deflated Sharpe, PBO.
2. **Baselines** for the walk-forward pick: the same rules at the same clock
   time on random days without news (30 seeds), always long at the same
   moments, each release type alone, and by year.
3. **Not allowed on Alpha, for reference**: entering 1 minute after the
   release, and the spread at 1, 5 and 15 minutes after vs a normal minute.

Returns are basis points of price per trade, 1x notional; costs are the
quoted bid/ask at the entry and exit minutes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest_report import load_candles  # noqa: E402
from quant_lab.forex import news_gold as G  # noqa: E402
from quant_lab.research.lab_progress import LabProgress  # noqa: E402
from strategy_lab import Family, analyse, ann_sharpe, grade  # noqa: E402

HERE = Path(__file__).resolve().parent
SETS = {"all": ["CPI", "NFP", "PCE", "FOMC"], "08:30": ["CPI", "NFP", "PCE"], "FOMC": ["FOMC"]}
N_SEEDS = 30


def settings() -> List[tuple]:
    out = []
    for ev in SETS:
        for w in (1, 5):
            for e in (5, 15):
                for mode in ("follow", "fade"):
                    for h in (15, 60, 240):
                        out.append((f"{ev}, first move {w}m, enter +{e}m, {mode}, hold {h}m",
                                    {"ev": ev, "w": w, "e": e, "mode": mode, "h": h}))
    return out


def daily(t: pd.DataFrame, cal: pd.DatetimeIndex) -> pd.Series:
    idx = pd.DatetimeIndex(t.index).tz_convert(G.NY).tz_localize(None).normalize()
    return pd.Series(t["bps_net"].to_numpy() / 1e4, index=idx).groupby(level=0).sum().reindex(cal, fill_value=0.0)


def stats(t: pd.DataFrame, cal) -> dict:
    n = len(t)
    r = t["bps_net"]
    sd = r.std(ddof=1) if n > 1 else np.nan
    return {"n": n, "per_yr": n / (len(cal) / 261), "net": r.mean() if n else np.nan,
            "mid": t["bps_mid"].mean() if n else np.nan, "win": (r > 0).mean() if n else np.nan,
            "t": r.mean() / sd * np.sqrt(n) if n > 1 and sd > 0 else np.nan, "sharpe": ann_sharpe(daily(t, cal)),
            "spread": t["spread_bps"].mean() if n else np.nan}


def fmt(name, s):
    return (f"{name}: {s['n']} trades ({s['per_yr']:.0f}/yr), bps mid {s['mid']:+.2f}, bps net {s['net']:+.2f}, "
            f"win {s['win'] * 100:.0f}%, t {s['t']:+.2f}, Sharpe {s['sharpe']:+.2f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(HERE / "data" / "oanda"))
    ap.add_argument("--instrument", default="XAU_USD")
    ap.add_argument("--out", default=str(HERE / "reports" / "gold_news.txt"))
    ap.add_argument("--idea", default="gold-news")
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    a = ap.parse_args(argv)
    df = load_candles(a.instrument, "M1", Path(a.data_dir))
    q = G.Quotes(df)
    ev_all = G.load_events()
    ev_all = ev_all[(ev_all["ts"] > df.index[0]) & (ev_all["ts"] < df.index[-1])].reset_index(drop=True)
    ny = df.index.tz_convert(G.NY).tz_localize(None).normalize()
    cal = pd.bdate_range(ny[0], ny[-1])
    sets = settings()
    prog = LabProgress(a.idea, len(sets) + 2 * a.seeds + 20)
    out = [f"== Gold around US news, {a.instrument} M1, {cal[0]:%Y-%m-%d} to {cal[-1]:%Y-%m-%d}",
           "releases: " + ", ".join(f"{k} {v}" for k, v in ev_all["name"].value_counts().items())]

    def evs(key):
        return ev_all[ev_all["name"].isin(SETS[key])]

    fam = Family("gold news", "follow/fade the first move after US releases")
    st, tr = {}, {}
    for lab, p in sets:
        tr[lab] = G.trades(q, evs(p["ev"])["ts"], p["w"], p["e"], p["h"], p["mode"])
        st[lab] = stats(tr[lab], cal)
        fam.trials[lab] = daily(tr[lab], cal)
        fam.trades_per_year[lab] = st[lab]["per_yr"]
        fam.cost_per_year[lab] = 0.0
        prog.advance(1, lab)
    analyse(fam)
    r = fam.result
    frozen = r["picks"][-1][2]
    p = dict(sets)[frozen]
    out += [f"grid ({len(sets)} settings): WF Sharpe {r['wfo_sharpe']:.2f}, DSR {r['dsr']:.2f}, PBO {r['pbo']:.2f}, "
            f"blend {r['blend_sharpe']:.2f}, median {r['median_trial_sharpe']:.2f}, naive {r['naive_sharpe']:.2f}, "
            f"grade {grade(r)}",
            f"settings with bps net > 0: {sum(np.nan_to_num(s['net']) > 0 for s in st.values())} of {len(st)} "
            f"(at mid: {sum(np.nan_to_num(s['mid']) > 0 for s in st.values())})",
            "walk-forward picks (last 4): " + "; ".join(f"{a_:%Y-%m}: {c}" for a_, b, c in r["picks"][-4:]),
            "", "frozen (last pick): " + fmt(frozen, st[frozen])]
    t = tr[frozen]
    out.append("  by year (bps net summed): " + ", ".join(
        f"{y} {v.sum():+.0f} ({len(v)})" for y, v in t["bps_net"].groupby(t.index.year)))
    for name in SETS["all"]:
        if name in SETS[p["ev"]]:
            sub = G.trades(q, ev_all[ev_all["name"] == name]["ts"], p["w"], p["e"], p["h"], p["mode"])
            out.append("  " + fmt(f"{name} only", stats(sub, cal)))
    lg = G.trades(q, evs(p["ev"])["ts"], p["w"], p["e"], p["h"], "long")
    out.append("  " + fmt("always long, same moments", stats(lg, cal)))
    rng = np.random.default_rng(7)
    rs = []
    for k in range(a.seeds):
        rt = G.random_times(evs(p["ev"]), rng)
        rs.append(stats(G.trades(q, rt, p["w"], p["e"], p["h"], p["mode"]), cal))
        prog.advance(1, f"random {k}")
    out.append(f"  same rules at the same clock time on random no-news days ({a.seeds} seeds): "
               f"bps mid {np.nanmean([x['mid'] for x in rs]):+.2f}, net {np.nanmean([x['net'] for x in rs]):+.2f}, "
               f"Sharpe {np.mean([x['sharpe'] for x in rs]):+.2f}; news beats {np.mean([x['sharpe'] < st[frozen]['sharpe'] for x in rs]) * 100:.0f}%")

    # best of each family on all events, for the write-up
    out += ["", "-- by direction and event set (mean over w/e/h settings): bps mid, bps net"]
    for ev in SETS:
        for mode in ("follow", "fade"):
            xs = [st[l_] for l_, q_ in sets if q_["ev"] == ev and q_["mode"] == mode]
            out.append(f"  {ev} {mode}: {np.nanmean([x['mid'] for x in xs]):+.2f}, {np.nanmean([x['net'] for x in xs]):+.2f}")

    # not allowed on Alpha: enter 1 minute after the release
    out += ["", "-- reference, NOT allowed on Alpha: first move 1m, enter +1m"]
    for ev in SETS:
        for mode in ("follow", "fade"):
            for h in (15, 60):
                s = stats(G.trades(q, evs(ev)["ts"], 1, 1, h, mode), cal)
                out.append("  " + fmt(f"{ev}, {mode}, hold {h}m", s) + f", entry spread {s['spread']:.2f} bps")
    prog.advance(10, "reference")
    out += ["", "-- spread at entry (bps of price), news vs random no-news days at the same clock time"]
    rt = G.random_times(ev_all, np.random.default_rng(1))
    for e in (1, 5, 15, 60):
        s_news = G.trades(q, ev_all["ts"], 1, e, 1, "long")["spread_bps"].median()
        s_rand = G.trades(q, rt, 1, e, 1, "long")["spread_bps"].median()
        out.append(f"  +{e}m: news median {s_news:.2f}, normal median {s_rand:.2f}")
    prog.advance(10, "spreads")
    prog.finish()

    out += ["", "-- every setting: Sharpe, bps mid, bps net, trades/yr"]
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
