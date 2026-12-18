#!/usr/bin/env python
"""Does copying US Congress members' disclosed stock trades beat the S&P 500?

    python congress_lab.py --idea congress-copy      # writes reports/congress.txt

Rules: quant_lab/research/congress.py. Data (put in data/congress/):
congress_trades_latest.csv from capitolstockwatch.com (CC BY 4.0; filings in
2026 only) and prices.csv (date,ticker,open,close, Yahoo adjusted daily, from
data/congress/fetch_prices.py).

Same bar as every other test, adapted to stocks:

1. **Grid**: hold 5/21/63 trading days x purchases only / purchases and
   sales (sales shorted against SPY) x all trades / reported amount at least
   $15,001 / filed within 14 days / "follow the best" members = 24
   settings. Daily excess return over SPY of an equal-weight book of open
   copies. Anchored walk-forward, deflated Sharpe, PBO.
2. **Costs**: 0.1% a round trip.
3. **Baselines**: the same filings with a random traded ticker instead
   (same dates, sides and hold; 200 seeds), and the member's own timing
   (entering the day after the trade, which a copier can't do) to show what
   the 45-day disclosure lag costs.
4. **Holdout**: the House and the Senate separately.

With one year of filings this is a pilot. Published studies over longer
periods are summarised in docs/theory/strategy-congress-copy.md.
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

from quant_lab.core.wfo import param_grid  # noqa: E402
from quant_lab.research import congress as C  # noqa: E402
from quant_lab.research.lab_progress import LabProgress  # noqa: E402
from strategy_lab import Family, _label, analyse, ann_sharpe, grade  # noqa: E402

HERE = Path(__file__).resolve().parent
GRID = {"hold": [5, 21, 63], "sides": ["buys", "both"], "filter": ["all", "amount>=15k", "filed<=14d", "follow best"]}
COST, N_SEEDS = 0.001, 200


def _f(x, d=3):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:+.{d}f}"


def pick(ev: pd.DataFrame, p: dict, best: np.ndarray) -> np.ndarray:
    m = np.ones(len(ev), bool)
    if p["sides"] == "buys":
        m &= ev["side"].to_numpy() > 0
    if p["filter"] == "amount>=15k":
        m &= ev["amount"].fillna(0).to_numpy() >= 15001
    elif p["filter"] == "filed<=14d":
        m &= ev["delay"].to_numpy() <= 14
    elif p["filter"] == "follow best":
        m &= best
    return m


def summ(ev: pd.DataFrame, m: np.ndarray, dly: pd.Series) -> dict:
    x = ev["excess"].to_numpy()[m]
    n = len(x)
    sd = x.std(ddof=1) if n > 1 else np.nan
    active = dly[dly != 0]
    tt = active.mean() / active.std(ddof=1) * np.sqrt(len(active)) if len(active) > 2 else np.nan
    return {"n": n, "excess": float(x.mean()) if n else np.nan, "hit": float((x > 0).mean()) if n else np.nan,
            "t_trades": float(x.mean() / sd * np.sqrt(n)) if n > 1 and sd > 0 else np.nan,
            "t_daily": float(tt), "sharpe": ann_sharpe(dly)}


def line(name: str, s: dict) -> str:
    return (f"{name}: {s['n']} copies, mean excess vs SPY {_f(s['excess'] * 100, 2)}% per copy, beat SPY "
            f"{s['hit'] * 100 if s['n'] else 0:.0f}%, t(copies) {_f(s['t_trades'], 2)}, t(daily book) "
            f"{_f(s['t_daily'], 2)}, Sharpe of excess {_f(s['sharpe'], 2)}")


def run(trades: pd.DataFrame, px: C.Prices, rng, seeds: int, prog) -> List[str]:
    out = [f"== Congress copy-trading: {len(trades)} stock buys/sells with tickers, filed "
           f"{trades['filing_date'].min():%Y-%m-%d} to {trades['filing_date'].max():%Y-%m-%d}, "
           f"{trades['filer_name'].nunique()} members; prices {px.closes.index[0]:%Y-%m-%d} to "
           f"{px.closes.index[-1]:%Y-%m-%d}",
           f"filing delay: median {trades['delay'].median():.0f} days, mean {trades['delay'].mean():.0f}"]
    evs: Dict[int, pd.DataFrame] = {}
    best: Dict[int, np.ndarray] = {}
    for h in GRID["hold"]:
        prog.set_stage(f"events, hold {h}")
        evs[h] = C.events(trades, px, h, COST)
        best[h] = C.follow_best(evs[h])
        prog.advance(1, f"hold {h}")
    out.append(f"copies with prices: {len(evs[21])} ({(evs[21]['side'] > 0).sum()} buys); partial at data end "
               f"(21d): {evs[21]['partial'].sum()}")
    fam = Family("congress copy", "copy disclosed trades")
    st = {}
    for p in param_grid(GRID):
        ev = evs[p["hold"]]
        m = pick(ev, p, best[p["hold"]])
        dly = C.daily_excess(ev, px, m, cost=COST)
        lab = _label(p)
        st[lab] = summ(ev, m, dly)
        fam.trials[lab] = dly
        fam.trades_per_year[lab] = st[lab]["n"]
        fam.cost_per_year[lab] = 0.0
    prog.advance(1, "grid")
    analyse(fam)
    res = fam.result
    out += [f"grid ({len(st)} settings): WF Sharpe {res['wfo_sharpe']:.2f}, DSR {res['dsr']:.2f}, PBO {res['pbo']:.2f}, "
            f"blend {res['blend_sharpe']:.2f}, median {res['median_trial_sharpe']:.2f}, naive {res['naive_sharpe']:.2f}, "
            f"grade {grade(res)}",
            f"settings with positive mean excess: {sum(np.nan_to_num(s['excess']) > 0 for s in st.values())} of {len(st)}",
            "WF picks: " + "; ".join(f"{a:%Y-%m-%d}..{b:%Y-%m-%d} {p}" for a, b, p in res["picks"]), ""]
    frozen = res["picks"][-1][2]
    fp = dict((_label(p), p) for p in param_grid(GRID))[frozen]
    plain = {"hold": 21, "sides": "buys", "filter": "all"}
    for name, p in (("The video's version (copy every purchase, hold 21 days)", plain), (f"Frozen pick ({frozen})", fp)):
        ev = evs[p["hold"]]
        m = pick(ev, p, best[p["hold"]])
        s = st[_label(p)]
        sub = ev[m]
        rnd = [C.random_tickers(sub, px, p["hold"], rng, COST) for _ in range(seeds)]
        keys = set(zip(sub["filer"], sub["ticker"], sub["filing_date"]))
        mine = trades[[k in keys for k in zip(trades["filer_name"], trades["ticker"], trades["filing_date"])]]
        own = C.events(mine, px, p["hold"], COST, from_trade_date=True)
        own = own[own["side"] > 0] if p["sides"] == "buys" else own
        out += [f"-- {name}", "  " + line("copies", s),
                f"  random tickers, same dates ({seeds} seeds): mean excess {_f(np.nanmean(rnd) * 100, 2)}%, "
                f"95th pct {_f(np.nanpercentile(rnd, 95) * 100, 2)}%; copies beat {np.nanmean(np.array(rnd) < s['excess']) * 100:.0f}%",
                f"  member's own timing (day after the trade, not copyable): {len(own)} trades, mean excess "
                f"{_f(own['excess'].mean() * 100, 2)}%"]
        for ch in ("house", "senate"):
            mm = m & (ev["filer"].map(trades.drop_duplicates('filer_name').set_index('filer_name')['chamber'])
                      .astype(str).str.lower().to_numpy() == ch)
            out.append("  " + line(f"{ch} only", summ(ev, mm, C.daily_excess(ev, px, mm, cost=COST))))
        out.append("")
    prog.advance(1, "baselines")
    out += ["per setting (by Sharpe):"]
    out += ["  " + line(lab, s) for lab, s in sorted(st.items(), key=lambda kv: -np.nan_to_num(kv[1]["sharpe"], nan=-9))]
    ev = evs[21]
    b = ev[ev["side"] > 0].groupby("filer")["excess"].agg(["size", "mean"])
    b = b[b["size"] >= 10].sort_values("mean", ascending=False)
    out += ["", "members with 10+ purchases, 21-day mean excess (in-sample, for interest only):"]
    out += [f"  {f}: {int(r['size'])} buys, {r['mean'] * 100:+.2f}%" for f, r in b.head(8).iterrows()]
    out += ["  ..."] + [f"  {f}: {int(r['size'])} buys, {r['mean'] * 100:+.2f}%" for f, r in b.tail(3).iterrows()]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", default=str(HERE / "data" / "congress"))
    ap.add_argument("--out", default=str(HERE / "reports" / "congress.txt"))
    ap.add_argument("--idea", default="congress-copy")
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    a = ap.parse_args(argv)
    t0 = _time.time()
    d = Path(a.data_dir)
    prog = LabProgress(a.idea, len(GRID["hold"]) + 2)
    trades = C.clean_trades(pd.read_csv(d / "congress_trades_latest.csv"))
    px = C.Prices.from_long(pd.read_csv(d / "prices.csv"))
    lines = run(trades, px, np.random.default_rng(7), a.seeds, prog)
    prog.finish()
    text = "\n".join(lines)
    print(text)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text + "\n", encoding="utf-8")
    print(f"wrote {a.out} in {_time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
