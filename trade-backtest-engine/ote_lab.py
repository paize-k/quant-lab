#!/usr/bin/env python
"""Does an OTE pullback (62-79% Fibonacci retracement) have an edge on index CFDs?

    python fetch_forex_history.py --pairs SPX500_USD,NAS100_USD,US30_USD,DE30_EUR --granularity M5 --days 2920
    python ote_lab.py --idea ote-pullback       # writes reports/ote.html

Rules: quant_lab/forex/strategies/ote.py, the chart-only half of the "OTEX"
TikTok idea (ICT optimal trade entry): after an impulse leg that breaks
structure, rest a limit order in the 62-79% retracement of the leg, stop
beyond the leg's start, target the leg's end (or the -27% extension).

Same bar as every other test (see docs/strategy-scoreboard.md):

1. **Discovery set**: Nasdaq 100 and S&P 500 CFDs, 5-minute bid/ask candles.
   24 settings: swing pivot 3/6 bars x fib 0.62/0.705/0.79 x minimum leg
   0.25/0.5 daily ATR x target swing/extension. Anchored walk-forward,
   deflated Sharpe, PBO, median setting, blend.
2. **R at mid vs after costs**, as in ifvg_lab.py.
3. **Baselines** for the setting walk-forward picks last. The key one is
   **random depth**: the same setups, but the limit sits at a depth drawn at
   random from 30-90% of the leg (30 seeds). If the OTE zone doesn't beat
   random depths, the Fibonacci numbers add nothing. Plus 30 coin-flip
   directions, every trade reversed, and long setups only.
4. **Untouched instruments**: every setting on the Dow (US30_USD) and the DAX
   (DE30_EUR, Frankfurt session 09:00-17:30).

Flat by the cash close, so no overnight financing.
"""

from __future__ import annotations

import argparse
import html
import multiprocessing as mp
import sys
from datetime import date
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest_report import CSS, _png  # noqa: E402
from ifvg_lab import Universe, _f, as_family, run_universe  # noqa: E402
from quant_lab.core.wfo import param_grid  # noqa: E402
from quant_lab.forex.strategies.ote import OTEPullback  # noqa: E402
from quant_lab.research.lab_progress import LabProgress  # noqa: E402
from strategy_lab import _label, ann_sharpe, grade  # noqa: E402

HERE = Path(__file__).resolve().parent
GRID = {
    "pivot": [3, 6],
    "fib": [0.62, 0.705, 0.79],
    "min_leg_atr": [0.25, 0.5],
    "target": ["swing", "ext"],
}
DAX = {"tz": "Europe/Berlin", "open_time": "09:00", "close_time": "17:30", "entry_cutoff": "16:30"}
PER_INST = {"DE30_EUR": DAX, "DE40_EUR": DAX}
DISCOVERY = ("Discovery: Nasdaq 100 + S&P 500, M5", ["NAS100_USD", "SPX500_USD"], "M5")
HOLDOUTS = [("Dow 30, M5", ["US30_USD"], "M5"), ("DAX, M5", ["DE30_EUR"], "M5")]
N_SEEDS = 30


def settings() -> list:
    return [(_label(p), p) for p in param_grid(GRID)]


def yearly(r: pd.Series) -> pd.Series:
    return r.groupby(r.index.year).sum() * 100


def write(path: Path, disc: Universe, fam, frozen: str, base: dict, holds: List[Universe], labels: List[str]) -> None:
    r = fam.result
    st = {lab: disc.stats(lab) for lab in labels}
    mids = np.array([st[l]["r_mid"] for l in labels])
    nets = np.array([st[l]["r_net"] for l in labels])
    g = grade(r)
    real = disc.stats(frozen)
    coin = np.array([s["sharpe"] for s in base["coin"]])
    pct = float((coin < real["sharpe"]).mean() * 100)
    fade_s = base["fade"]
    rnd = np.array([s["sharpe"] for s in base["rand"]])
    rpct = float((rnd < real["sharpe"]).mean() * 100)
    rand_mean = {k: float(np.mean([s[k] for s in base["rand"]])) for k in ("trades_yr", "r_mid", "r_net", "sharpe", "ret_yr")}

    # per-instrument and holdout rows for the frozen setting
    def row(name, u: Universe, lab: str, insts=None) -> str:
        sub = Universe(name, insts or u.insts, u.gran)
        sub.runs = {lab: {i: u.runs[lab][i] for i in (insts or u.runs[lab])}}
        s = sub.stats(lab)
        return (f"<tr><th>{html.escape(name)}</th><td>{s['trades_yr']:.0f}</td><td>{_f(s['r_mid'], sign=True)}</td>"
                f"<td>{_f(s['r_net'], sign=True)}</td><td>{_f(s['sharpe'])}</td><td>{s['ret_yr']:+.1f}%</td>"
                f"<td>{s['dd']:.0f}%</td></tr>")

    inst_rows = "".join(row(i, disc, frozen, [i]) for i in disc.runs[frozen])
    hold_rows = ""
    for u in holds:
        if not u.runs:
            hold_rows += f"<tr><th>{html.escape(u.name)}</th><td colspan=6 class=mut>skipped: no data</td></tr>"
            continue
        blend = ann_sharpe(pd.DataFrame({l: u.portfolio(l) for l in labels}).fillna(0).mean(axis=1))
        pos = np.mean([u.stats(l)["sharpe"] > 0 for l in labels]) * 100
        hold_rows += row(u.name, u, frozen).replace("</tr>", f"<td>{_f(blend)}</td><td>{pos:.0f}%</td></tr>")
    base_rows = ""
    for name, s in (("OTE pullback (frozen setting)", real), ("Every trade reversed", fade_s), ("Long setups only", base["long"])):
        base_rows += (f"<tr><th>{name}</th><td>{s['trades_yr']:.0f}</td><td>{_f(s['r_mid'], sign=True)}</td>"
                      f"<td>{_f(s['r_net'], sign=True)}</td><td>{_f(s['sharpe'])}</td><td>{s['ret_yr']:+.1f}%</td>"
                      f"<td>{s['dd']:.0f}%</td></tr>")
    base_rows += (f"<tr><th>Coin-flip direction ({len(coin)} seeds, mean)</th><td>{real['trades_yr']:.0f}</td>"
                  f"<td>{_f(np.mean([s['r_mid'] for s in base['coin']]), sign=True)}</td>"
                  f"<td>{_f(np.mean([s['r_net'] for s in base['coin']]), sign=True)}</td>"
                  f"<td>{_f(float(coin.mean()))}</td><td>{np.mean([s['ret_yr'] for s in base['coin']]):+.1f}%</td><td></td></tr>")
    base_rows += (f"<tr><th>Random depth 30-90%, same setups ({len(rnd)} seeds, mean)</th><td>{rand_mean['trades_yr']:.0f}</td>"
                  f"<td>{_f(rand_mean['r_mid'], sign=True)}</td><td>{_f(rand_mean['r_net'], sign=True)}</td>"
                  f"<td>{_f(rand_mean['sharpe'])}</td><td>{rand_mean['ret_yr']:+.1f}%</td><td></td></tr>")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    ax.scatter(mids, nets, s=18, color="#2f6f5e")
    ax.axhline(0, color="grey", lw=0.6), ax.axvline(0, color="grey", lw=0.6)
    ax.set_xlabel("avg R per trade at mid (no costs)"), ax.set_ylabel("avg R per trade after costs")
    ax.set_title(f"{len(labels)} settings, discovery set"), ax.grid(alpha=0.3)
    ax = axes[1]
    ax.hist(coin, bins=15, color="#b9b5aa", alpha=0.8, label="coin-flip direction")
    ax.hist(rnd, bins=15, color="#3a6fb0", alpha=0.5, label="random depth")
    ax.axvline(real["sharpe"], color="#2f6f5e", lw=2, label=f"OTE ({real['sharpe']:.2f})")
    ax.axvline(fade_s["sharpe"], color="#b04a3a", lw=2, ls="--", label=f"reversed ({fade_s['sharpe']:.2f})")
    ax.set_xlabel("portfolio Sharpe"), ax.set_title(f"Baselines, {len(coin)} seeds each")
    ax.legend(fontsize=8), ax.grid(alpha=0.3)
    chart1 = _png(fig)

    fig, ax = plt.subplots(figsize=(10, 3.6))
    eq = r["wfo"].cumsum() * 100
    ax.plot(eq.index, eq.values, color="#2f6f5e", lw=1.2, label="walk-forward (unseen years)")
    bl = pd.DataFrame(fam.trials).fillna(0).mean(axis=1).cumsum() * 100
    ax.plot(bl.index, bl.values, color="#8a877d", lw=1, label=f"all {len(labels)} settings blended")
    ax.axhline(0, color="grey", lw=0.6), ax.grid(alpha=0.3), ax.legend(fontsize=8)
    ax.set_ylabel("cumulative return, % of start"), ax.set_title("NAS100 + SPX500, 0.5% risk per trade each")
    chart2 = _png(fig)

    yrs = yearly(disc.portfolio(frozen))
    yl = yearly(base["rand_daily"])
    year_rows = "".join(f"<tr><td>{y}</td><td>{yrs.get(y, 0):+.1f}%</td><td>{yl.get(y, 0):+.1f}%</td></tr>"
                        for y in yrs.index)
    trials = "".join(
        f"<tr><td style='text-align:left'>{html.escape(l)}</td><td>{st[l]['trades_yr']:.0f}</td>"
        f"<td>{_f(st[l]['r_mid'], sign=True)}</td><td>{_f(st[l]['r_net'], sign=True)}</td>"
        f"<td>{_f(st[l]['sharpe'])}</td><td>{st[l]['cost_yr']:.1f}%</td></tr>"
        for l in sorted(labels, key=lambda l: -st[l]["sharpe"]))
    picks = "".join(f"<tr><td>{a:%Y-%m-%d}</td><td>{b:%Y-%m-%d}</td><td style='text-align:left'>{html.escape(p)}</td></tr>"
                    for a, b, p in r["picks"])

    verdict = (f"<b>Verdict: {g}.</b> Walk-forward Sharpe on Nasdaq + S&amp;P is <b>{r['wfo_sharpe']:.2f}</b> "
               f"(deflated Sharpe {r['dsr']:.2f}, PBO {r['pbo']:.2f}). {np.mean(mids > 0) * 100:.0f}% of settings "
               f"make money per trade before costs, {np.mean(nets > 0) * 100:.0f}% after. The frozen setting beats "
               f"{pct:.0f}% of coin-flip versions of itself and {rpct:.0f}% of the same setups at random depths "
               f"(random depths average {_f(rand_mean['r_mid'], sign=True)}R at mid vs {_f(real['r_mid'], sign=True)}R).")
    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content='width=device-width,initial-scale=1'><title>OTE pullback</title>
<style>{CSS}</style></head><body><main>
<h1>OTE pullback on index CFDs</h1>
<p class=mut>Generated {date.today():%d %b %Y}. OANDA 5-minute bid/ask candles. Rules:
quant_lab/forex/strategies/ote.py. Theory and review guide: docs/theory/strategy-ote.md.</p>
<div class='card verdict'>{verdict}</div>
<h2>1. Discovery set</h2>
<table><thead><tr><th>Walk-forward Sharpe</th><th>WF return / yr</th><th>WF max DD</th><th>Naive best Sharpe</th>
<th>Median setting</th><th>All-settings blend</th><th>Deflated Sharpe</th><th>PBO</th></tr></thead>
<tbody><tr><td>{_f(r['wfo_sharpe'])}</td><td>{r['wfo_return_ann']:+.1f}%</td><td>{r['wfo_dd']:.0f}%</td>
<td>{_f(r['naive_sharpe'])}</td><td>{_f(r['median_trial_sharpe'])}</td><td>{_f(r['blend_sharpe'])}</td>
<td>{_f(r['dsr'])}</td><td>{_f(r['pbo'])}</td></tr></tbody></table>
<img alt='walk-forward equity' src='{chart2}'>
<p class=mut>The walk-forward line switches settings each window, so its return and drawdown come from whichever
setting it picked then; it is not the frozen setting below.</p>
<p class=mut>Frozen setting (picked by walk-forward for the last window): <code>{html.escape(frozen)}</code></p>
<table><thead><tr><th>Instrument</th><th>Trades / yr</th><th>Avg R at mid</th><th>Avg R after costs</th>
<th>Sharpe</th><th>Return / yr</th><th>Max DD</th></tr></thead><tbody>{inst_rows}</tbody></table>
<h2>2. Baselines: does the 62-79% zone beat random depths?</h2>
<img alt='costs and baselines' src='{chart1}'>
<table><thead><tr><th>Version</th><th>Trades / yr</th><th>Avg R at mid</th><th>Avg R after costs</th><th>Sharpe</th>
<th>Return / yr</th><th>Max DD</th></tr></thead><tbody>{base_rows}</tbody></table>
<table><thead><tr><th>Year</th><th>OTE (frozen)</th><th>Random depth (mean)</th></tr></thead><tbody>{year_rows}</tbody></table>
<h2>3. Untouched instruments</h2>
<table><thead><tr><th>Data</th><th>Trades / yr</th><th>Avg R at mid</th><th>Avg R after costs</th><th>Sharpe</th>
<th>Return / yr</th><th>Max DD</th><th>All-settings blend</th><th>Settings positive</th></tr></thead>
<tbody>{hold_rows}</tbody></table>
<h2>How to read this</h2>
<p><b>Avg R</b>: profit per trade in units of the amount risked; "at mid" is before the spread. Costs are the
real OANDA bid/ask spreads at the moment of each fill. Risk is 0.5% of $100k per trade per instrument, at most
two trades per index per day, flat by the cash close. Grades as in the strategy comparison: "Credible" needs
walk-forward Sharpe above 0.5, deflated Sharpe above 0.9 and PBO below 0.3.</p>
<h2>Every setting, discovery set (in-sample)</h2>
<table><thead><tr><th>test from</th><th>to</th><th style='text-align:left'>setting picked</th></tr></thead>{picks}</table>
<table><thead><tr><th style='text-align:left'>setting</th><th>trades/yr</th><th>avg R at mid</th>
<th>avg R after costs</th><th>Sharpe</th><th>costs/yr</th></tr></thead><tbody>{trials}</tbody></table>
</main></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(HERE / "data" / "oanda"))
    ap.add_argument("--out", default=str(HERE / "reports" / "ote.html"))
    ap.add_argument("--idea", default="ote-pullback", help="id in strategy_search.json, for the progress bar")
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count()))
    a = ap.parse_args(argv)
    data_dir = Path(a.data_dir)
    sets = settings()
    labels = [l for l, _ in sets]
    cls = OTEPullback
    n_disc = len(DISCOVERY[1])
    total = n_disc * len(sets) + n_disc * (2 * a.seeds + 2) + sum(len(i) for _, i, _ in HOLDOUTS) * len(sets)
    prog = LabProgress(a.idea, total)

    with mp.Pool(a.workers) as pool:
        disc = Universe(*DISCOVERY)
        run_universe(disc, sets, data_dir, pool, cls, PER_INST, prog)
        if not disc.runs:
            raise SystemExit("no discovery data: download M5 for NAS100_USD and SPX500_USD first")
        fam = as_family(disc, labels)
        frozen = fam.result["picks"][-1][2]
        params = dict(sets)[frozen]

        bl = Universe("baselines", disc.insts, disc.gran)
        extra = [(f"coin{s}", {**params, "flip": 0.5, "seed": s}) for s in range(1, a.seeds + 1)]
        extra += [(f"rand{s}", {**params, "fib": "random", "seed": s}) for s in range(1, a.seeds + 1)]
        extra += [("fade", {**params, "flip": 1.0}), ("long", {**params, "sides": "long"})]
        run_universe(bl, extra, data_dir, pool, cls, PER_INST, prog)
        base = {"coin": [bl.stats(f"coin{s}") for s in range(1, a.seeds + 1)],
                "rand": [bl.stats(f"rand{s}") for s in range(1, a.seeds + 1)],
                "fade": bl.stats("fade"), "long": bl.stats("long"),
                "rand_daily": pd.DataFrame({s: bl.portfolio(f"rand{s}") for s in range(1, a.seeds + 1)}).fillna(0).mean(axis=1)}

        holds = []
        for name, insts, gran in HOLDOUTS:
            u = Universe(name, insts, gran)
            run_universe(u, sets, data_dir, pool, cls, PER_INST, prog)
            holds.append(u)
    prog.finish()

    write(Path(a.out), disc, fam, frozen, base, holds, labels)
    r = fam.result
    print(f"discovery: WF Sharpe {r['wfo_sharpe']:.2f}, DSR {r['dsr']:.2f}, PBO {r['pbo']:.2f}, "
          f"blend {r['blend_sharpe']:.2f}, median {r['median_trial_sharpe']:.2f}, naive {r['naive_sharpe']:.2f}, "
          f"grade {grade(r)}")
    s = disc.stats(frozen)
    print(f"frozen: {frozen}: Sharpe {s['sharpe']:.2f}, R mid {s['r_mid']:+.3f}, R net {s['r_net']:+.3f}, "
          f"{s['trades_yr']:.0f} trades/yr, {s['ret_yr']:+.1f}%/yr, DD {s['dd']:.0f}%")
    coin = np.array([c["sharpe"] for c in base["coin"]])
    rnd = np.array([c["sharpe"] for c in base["rand"]])
    print(f"coin mean {coin.mean():.2f}, beat {(coin < s['sharpe']).mean() * 100:.0f}%; fade {base['fade']['sharpe']:.2f}; "
          f"long only {base['long']['sharpe']:.2f} (R net {base['long']['r_net']:+.3f}, {base['long']['trades_yr']:.0f}/yr)")
    print(f"random depth: mean Sharpe {rnd.mean():.2f}, beat {(rnd < s['sharpe']).mean() * 100:.0f}%, "
          f"R mid {np.mean([c['r_mid'] for c in base['rand']]):+.3f}, R net {np.mean([c['r_net'] for c in base['rand']]):+.3f}")
    for u in holds:
        if u.runs:
            h = u.stats(frozen)
            print(f"{u.name}: Sharpe {h['sharpe']:.2f}, R mid {h['r_mid']:+.3f}, R net {h['r_net']:+.3f}, "
                  f"{h['trades_yr']:.0f}/yr")
    print("\nper setting (discovery): sharpe, R mid, R net, trades/yr")
    for lab in sorted(labels, key=lambda l: -disc.stats(l)["sharpe"]):
        t = disc.stats(lab)
        print(f"  {lab}: {t['sharpe']:+.2f} {t['r_mid']:+.3f} {t['r_net']:+.3f} {t['trades_yr']:.0f}")
    for u in holds:
        if u.runs:
            sh = [u.stats(l)["sharpe"] for l in labels]
            mid = [u.stats(l)["r_mid"] for l in labels]
            print(f"{u.name}: best Sharpe {max(sh):.2f}, {sum(x > 0 for x in sh)}/{len(sh)} positive, "
                  f"mean R mid {np.mean(mid):+.3f}")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
