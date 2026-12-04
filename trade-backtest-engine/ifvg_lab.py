#!/usr/bin/env python
"""Does the inverse fair value gap (IFVG) have an edge after costs?

    python ifvg_lab.py                       # writes reports/ifvg.html

Needs OANDA bid/ask candles from fetch_forex_history.py in data/oanda:
H1 for the 7 majors (the discovery set), H1 for EUR_GBP, AUD_NZD, EUR_CHF,
AUD_CAD and XAU_USD, H4 for the majors and the index CFDs (SPX500_USD,
NAS100_USD, US30_USD, DE30_EUR), and M15/M5 for EUR_USD. Missing files are
skipped and listed in the report.

The rules are in quant_lab/forex/strategies/ifvg.py. The test is built so a
lucky backtest can't pass:

1. **Discovery set**: 48 settings on the 7 majors, 10 years of H1. Scored
   like strategy_lab.py: anchored walk-forward (settings picked on the past
   only), deflated Sharpe for the 48 tries, PBO, the median setting and an
   all-settings blend that picks nothing.
2. **Before and after costs**: average R per trade at mid price (no spread)
   and after spread, swaps and financing. If it is not positive at mid, the
   pattern carries no information at all; if it is positive at mid but not
   after costs, it is real but too small to trade.
3. **Random baseline**: the same signals at the same moments, but with a
   coin-flip direction (30 seeds), and with every signal reversed. If IFVG
   direction is information, it should beat most coin flips.
4. **Untouched data**: the setting walk-forward would trade today is frozen
   and run on instruments and timeframes it never saw (crosses + gold H1,
   majors H4, index CFDs H4, EUR/USD M15 and M5).

Index CFDs: OANDA charges financing on the notional each night (roughly the
interest rate +/- 2.5%). The engine's cost table has none for indices, so a
flat 2.5% a year of notional is charged here on both sides for every night
held. That is the broker's markup only, which is the part you pay whichever
way you trade.
"""

from __future__ import annotations

import argparse
import html
import multiprocessing as mp
import sys
import time as _time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest_report import CSS, _bars, _png, load_candles  # noqa: E402
from quant_lab.core.wfo import param_grid  # noqa: E402
from quant_lab.forex.config import get_pair  # noqa: E402
from quant_lab.forex.config.pairs import is_index  # noqa: E402
from quant_lab.forex.engine import run_backtest  # noqa: E402
from quant_lab.forex.strategies.ifvg import IFVG  # noqa: E402
from strategy_lab import (CROSSES, EQ0, MAJORS, RATES, Family, _daily, _label, analyse, ann_sharpe,  # noqa: E402
                          grade, max_dd)

HERE = Path(__file__).resolve().parent
INDICES = ["SPX500_USD", "NAS100_USD", "US30_USD", "DE30_EUR"]
INDEX_FINANCING = 0.025      # a year, on notional, charged per night held
GRID = {
    "min_gap_atr": [0.1, 0.3],
    "rr": [1.0, 2.0, 3.0],
    "entry": ["close", "retest"],
    "killzones": [False, True],
    "bias_ema": [0, 200],
}
N_SEEDS = 30

DISCOVERY = ("Discovery: 7 majors, H1", MAJORS, "H1")
HOLDOUTS = [
    ("Crosses + gold, H1", CROSSES + ["XAU_USD"], "H1"),
    ("7 majors, H4", MAJORS, "H4"),
    ("Index CFDs, H4", INDICES, "H4"),
    ("EUR/USD, M15 (2 years)", ["EUR_USD"], "M15"),
    ("EUR/USD, M5 (2 years)", ["EUR_USD"], "M5"),
]


@dataclass
class Run:
    daily: pd.Series
    trades: int
    r_net: float          # sum of R after all costs
    r_mid: float          # sum of R at mid price (spread added back, no swaps/financing)
    cost_pct: float       # costs as % of starting equity
    years: float


@dataclass
class Universe:
    name: str
    insts: List[str]
    gran: str
    missing: List[str] = field(default_factory=list)
    runs: Dict[str, Dict[str, Run]] = field(default_factory=dict)   # label -> inst -> Run

    def portfolio(self, label: str) -> pd.Series:
        return pd.concat([r.daily for r in self.runs[label].values()], axis=1).fillna(0.0).sum(axis=1)

    def stats(self, label: str) -> dict:
        rs = list(self.runs[label].values())
        n = sum(r.trades for r in rs)
        yrs = max(r.years for r in rs)
        port = self.portfolio(label)
        return {"trades": n, "trades_yr": n / yrs if yrs else 0.0,
                "r_net": sum(r.r_net for r in rs) / n if n else float("nan"),
                "r_mid": sum(r.r_mid for r in rs) / n if n else float("nan"),
                "cost_yr": sum(r.cost_pct for r in rs) / yrs if yrs else 0.0,
                "sharpe": ann_sharpe(port), "ret_yr": float(port.sum() / yrs * 100) if yrs else 0.0,
                "dd": max_dd(port)}


# ---------------------------------------------------------------- runs ----
def _index_financing(res, inst: str) -> Tuple[pd.Series, Dict[int, float]]:
    """Nightly financing for index CFDs: a series of charges at each trade's
    exit time, and the charge per trade (keyed by id(trade))."""
    fx = RATES.get("EUR_USD", 1.0) if inst.endswith("_EUR") else 1.0
    rows, per_trade = [], {}
    for t in res.trades:
        nights = (t.exit_ts.date() - t.entry_ts.date()).days
        if nights > 0:
            c = abs(t.qty) * t.entry_price * fx * INDEX_FINANCING / 365 * nights
            rows.append((t.exit_ts, c))
            per_trade[id(t)] = c
    if not rows:
        return pd.Series(dtype=float), per_trade
    s = pd.Series([c for _, c in rows], index=pd.DatetimeIndex([ts for ts, _ in rows]))
    return s, per_trade


def run_one(strat: IFVG, bars, inst: str) -> Run:
    spec = get_pair(inst)
    res = run_backtest(strat, bars, spec, EQ0, rates=RATES)
    daily = _daily(res.equity)
    r_net = r_mid = costs = 0.0
    fin_by_trade = {}
    if is_index(inst):
        fin, fin_by_trade = _index_financing(res, inst)
        if len(fin):
            # book each charge on the first daily row at or after the exit
            pos = daily.index.searchsorted(fin.index)
            charge = np.zeros(len(daily))
            for p, c in zip(pos, fin.values):
                charge[min(p, len(daily) - 1)] += c
            daily = daily - charge / EQ0
    for t in res.trades:
        if not t.initial_risk:
            continue
        fin = fin_by_trade.get(id(t), 0.0)
        r_net += (t.net_pnl - fin) / t.initial_risk
        r_mid += (t.gross_pnl + t.slippage) / t.initial_risk
        costs += t.slippage + t.fees - t.carry + fin
    years = (bars[-1].ts - bars[0].ts).days / 365.25
    return Run(daily, len(res.trades), r_net, r_mid, costs / EQ0 * 100, years)


_BARS: Dict[Tuple[str, str, str], list] = {}     # per worker process: candles are parsed once


def job(args) -> Tuple[str, str, Dict[str, Run], float]:
    inst, gran, data_dir, settings, cls, fixed = args
    t0 = _time.time()
    key = (inst, gran, data_dir)
    if key not in _BARS:
        _BARS.clear()                           # keep at most one instrument in memory
        _BARS[key] = _bars(load_candles(inst, gran, Path(data_dir)), inst)
    bars = _BARS[key]
    out = {lab: run_one(cls(**fixed, **params), bars, inst) for lab, params in settings}
    return inst, gran, out, _time.time() - t0


CHUNK = 4   # settings per job, so the progress bar moves in small steps


def run_universe(u: Universe, settings: List[Tuple[str, dict]], data_dir: Path, pool,
                 cls=IFVG, per_inst: Optional[Dict[str, dict]] = None, progress=None) -> None:
    """Run every setting on every instrument of ``u`` that has data.
    ``per_inst`` adds fixed parameters for some instruments (e.g. a DAX
    session time zone). ``progress`` (a ``LabProgress``) is advanced as runs
    finish; runs skipped for missing data count as done."""
    have = []
    for inst in u.insts:
        if (data_dir / f"{inst}_{u.gran}.csv").exists():
            have.append(inst)
        else:
            u.missing.append(inst)
    if progress is not None:
        progress.set_stage(u.name)
        if len(have) < len(u.insts):
            progress.advance((len(u.insts) - len(have)) * len(settings))
    chunks = [settings[k:k + CHUNK] for k in range(0, len(settings), CHUNK)]
    jobs = [(i, u.gran, str(data_dir), c, cls, (per_inst or {}).get(i, {})) for i in have for c in chunks]
    secs_by: Dict[str, float] = {}
    for inst, gran, out, secs in pool.imap_unordered(job, jobs):
        secs_by[inst] = secs_by.get(inst, 0.0) + secs
        for lab, run in out.items():
            u.runs.setdefault(lab, {})[inst] = run
        if progress is not None:
            progress.advance(len(out))
    for inst in have:
        print(f"  {u.name}: {inst} {len(settings)} runs ({secs_by.get(inst, 0):.0f}s cpu)", file=sys.stderr)


def grid_settings() -> List[Tuple[str, dict]]:
    return [(_label(p), p) for p in param_grid(GRID)]


def as_family(u: Universe, labels: List[str]) -> Family:
    fam = Family(u.name, "")
    for lab in labels:
        fam.trials[lab] = u.portfolio(lab)
        st = u.stats(lab)
        fam.cost_per_year[lab] = st["cost_yr"]
        fam.trades_per_year[lab] = st["trades_yr"]
    analyse(fam)
    return fam


# -------------------------------------------------------------- report ----
def _f(x, d=2, sign=False):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "n/a"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def write(path: Path, disc: Universe, fam: Family, frozen: str, base: dict,
          holds: List[Universe]) -> None:
    r = fam.result
    labels = list(GRID_LABELS)
    st = {lab: disc.stats(lab) for lab in labels}
    mids = np.array([st[l]["r_mid"] for l in labels])
    nets = np.array([st[l]["r_net"] for l in labels])
    g = grade(r)

    # baseline
    real = disc.stats(frozen)["sharpe"]
    coin = np.array(base["coin"])
    pct = float((coin < real).mean() * 100)
    fade = base["fade"]

    hold_rows = ""
    for u in holds:
        if not u.runs:
            hold_rows += (f"<tr><th>{html.escape(u.name)}</th><td colspan=8 class=mut>skipped: no data for "
                          f"{html.escape(', '.join(u.missing))}</td></tr>")
            continue
        s = u.stats(frozen)
        blend = ann_sharpe(pd.DataFrame({l: u.portfolio(l) for l in labels}).fillna(0).mean(axis=1))
        pos = np.mean([u.stats(l)["sharpe"] > 0 for l in labels]) * 100
        miss = f" <span class=mut>(missing {', '.join(u.missing)})</span>" if u.missing else ""
        hold_rows += (f"<tr><th>{html.escape(u.name)}{miss}</th><td>{s['trades_yr']:.0f}</td>"
                      f"<td>{_f(s['r_mid'], sign=True)}</td><td>{_f(s['r_net'], sign=True)}</td>"
                      f"<td>{_f(s['sharpe'])}</td><td>{s['ret_yr']:+.1f}%</td><td>{s['dd']:.0f}%</td>"
                      f"<td>{_f(blend)}</td><td>{pos:.0f}%</td></tr>")

    # charts
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    ax.scatter(mids, nets, s=18, color="#2f6f5e")
    ax.axhline(0, color="grey", lw=0.6), ax.axvline(0, color="grey", lw=0.6)
    ax.set_xlabel("avg R per trade at mid (no costs)"), ax.set_ylabel("avg R per trade after costs")
    ax.set_title("48 settings, 7 majors H1"), ax.grid(alpha=0.3)
    ax = axes[1]
    ax.hist(coin, bins=15, color="#b9b5aa")
    ax.axvline(real, color="#2f6f5e", lw=2, label=f"IFVG ({real:.2f})")
    ax.axvline(fade, color="#b04a3a", lw=2, ls="--", label=f"reversed ({fade:.2f})")
    ax.set_xlabel("portfolio Sharpe"), ax.set_title(f"Coin-flip direction, {len(coin)} seeds")
    ax.legend(fontsize=8), ax.grid(alpha=0.3)
    chart1 = _png(fig)

    fig, ax = plt.subplots(figsize=(10, 3.6))
    eq = r["wfo"].cumsum() * 100
    ax.plot(eq.index, eq.values, color="#2f6f5e", lw=1.2, label="walk-forward (unseen years)")
    bl = pd.DataFrame(fam.trials).fillna(0).mean(axis=1).cumsum() * 100
    ax.plot(bl.index, bl.values, color="#8a877d", lw=1, label="all 48 settings blended")
    ax.axhline(0, color="grey", lw=0.6), ax.grid(alpha=0.3), ax.legend(fontsize=8)
    ax.set_ylabel("cumulative return, % of start"), ax.set_title("7 majors H1, 0.5% risk per trade per pair")
    chart2 = _png(fig)

    trials = ""
    for lab in sorted(labels, key=lambda l: -st[l]["sharpe"]):
        s = st[lab]
        trials += (f"<tr><td style='text-align:left'>{html.escape(lab)}</td><td>{s['trades_yr']:.0f}</td>"
                   f"<td>{_f(s['r_mid'], sign=True)}</td><td>{_f(s['r_net'], sign=True)}</td>"
                   f"<td>{_f(s['sharpe'])}</td><td>{s['cost_yr']:.1f}%</td></tr>")
    picks = "".join(f"<tr><td>{a:%Y-%m-%d}</td><td>{b:%Y-%m-%d}</td><td style='text-align:left'>{html.escape(p)}</td></tr>"
                    for a, b, p in r["picks"])

    share_mid = float((mids > 0).mean() * 100)
    share_net = float((nets > 0).mean() * 100)
    verdict = (f"<b>Verdict: {g}.</b> Walk-forward Sharpe on the 7 majors is <b>{r['wfo_sharpe']:.2f}</b> "
               f"(deflated Sharpe {r['dsr']:.2f}, PBO {r['pbo']:.2f}). "
               f"{share_mid:.0f}% of the 48 settings make money per trade at mid price, before any spread, and "
               f"{share_net:.0f}% after costs. The setting walk-forward would trade today beats "
               f"{pct:.0f}% of coin-flip-direction versions of itself.")

    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content='width=device-width,initial-scale=1'><title>IFVG backtest</title>
<style>{CSS}</style></head><body><main>
<h1>Inverse fair value gap (IFVG)</h1>
<p class=mut>Generated {date.today():%d %b %Y}. OANDA bid/ask candles. Rules: quant_lab/forex/strategies/ifvg.py.
Theory and review guide: docs/theory/strategy-ifvg.md.</p>
<div class='card verdict'>{verdict}</div>

<h2>1. Discovery set: 7 majors, 10 years of H1</h2>
<table><thead><tr><th>Walk-forward Sharpe</th><th>WF return / yr</th><th>WF max DD</th><th>Naive best Sharpe</th>
<th>Median setting</th><th>All-settings blend</th><th>Deflated Sharpe</th><th>PBO</th></tr></thead>
<tbody><tr><td>{_f(r['wfo_sharpe'])}</td><td>{r['wfo_return_ann']:+.1f}%</td><td>{r['wfo_dd']:.0f}%</td>
<td>{_f(r['naive_sharpe'])}</td><td>{_f(r['median_trial_sharpe'])}</td><td>{_f(r['blend_sharpe'])}</td>
<td>{_f(r['dsr'])}</td><td>{_f(r['pbo'])}</td></tr></tbody></table>
<img alt='walk-forward equity' src='{chart2}'>

<h2>2. Is there any signal before costs? And does direction beat a coin flip?</h2>
<img alt='mid vs net R, and random baseline' src='{chart1}'>
<p>Left: each dot is one setting. Right of the vertical line means the pattern makes money per trade before
the spread is paid; above the horizontal line means it still does after costs. Right: the setting
walk-forward picks last (<code>{html.escape(frozen)}</code>) against {len(coin)} versions that take the
same trades at the same moments with a random direction, and one that takes every trade the other way.
The IFVG beats {pct:.0f}% of the coin flips. To call direction "information" we want 95%+.</p>

<h2>3. Untouched data: frozen setting on instruments and timeframes it never saw</h2>
<p class=mut>Frozen setting: <code>{html.escape(frozen)}</code>. "All-settings blend" and "settings positive"
use all 48 settings on that data, so nothing is picked.</p>
<table><thead><tr><th>Data</th><th>Trades / yr</th><th>Avg R at mid</th><th>Avg R after costs</th><th>Sharpe</th>
<th>Return / yr</th><th>Max DD</th><th>All-settings blend Sharpe</th><th>Settings positive</th></tr></thead>
<tbody>{hold_rows}</tbody></table>

<h2>How to read this</h2>
<p><b>Avg R</b>: profit per trade in units of the amount risked. +0.10R means each trade made 10% of its
risk on average. At mid means before the spread, which shows whether the pattern itself predicts anything.</p>
<p><b>Walk-forward, deflated Sharpe, PBO</b>: as in the strategy comparison report. Grade "Credible" needs
walk-forward Sharpe above 0.5, deflated Sharpe above 0.9 and PBO below 0.3.</p>
<p><b>Costs</b>: real OANDA bid/ask spreads from the candles, the fixed swap table for FX, and 2.5% a year of
notional for index CFD financing. Risk is 0.5% of a $100k account per trade per instrument, with the live
bot's daily-loss and loss-streak breakers.</p>

<h2>Every setting, discovery set (in-sample)</h2>
<p class=mut>Setting walk-forward picked for each test window:</p>
<table><thead><tr><th>test from</th><th>to</th><th style='text-align:left'>setting</th></tr></thead>{picks}</table>
<table><thead><tr><th style='text-align:left'>setting</th><th>trades/yr</th><th>avg R at mid</th>
<th>avg R after costs</th><th>Sharpe</th><th>costs/yr</th></tr></thead><tbody>{trials}</tbody></table>
</main></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")


GRID_LABELS: List[str] = []


def main(argv=None) -> int:
    global GRID_LABELS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(HERE / "data" / "oanda"))
    ap.add_argument("--out", default=str(HERE / "reports" / "ifvg.html"))
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count()))
    a = ap.parse_args(argv)
    data_dir = Path(a.data_dir)
    settings = grid_settings()
    GRID_LABELS = [lab for lab, _ in settings]

    with mp.Pool(a.workers) as pool:
        disc = Universe(*DISCOVERY)
        run_universe(disc, settings, data_dir, pool)
        if not disc.runs:
            raise SystemExit("no discovery data: download H1 for the 7 majors first")
        fam = as_family(disc, GRID_LABELS)
        frozen = fam.result["picks"][-1][2]
        best = fam.result["naive_best"]
        params = dict(settings)[frozen]

        # random baseline on the discovery set
        bl = Universe("baseline", disc.insts, disc.gran)
        extra = [(f"coin{s}", {**params, "flip": 0.5, "seed": s}) for s in range(1, a.seeds + 1)]
        extra.append(("fade", {**params, "flip": 1.0}))
        run_universe(bl, extra, data_dir, pool)
        base = {"coin": [bl.stats(f"coin{s}")["sharpe"] for s in range(1, a.seeds + 1)],
                "fade": bl.stats("fade")["sharpe"]}

        holds = []
        for name, insts, gran in HOLDOUTS:
            u = Universe(name, insts, gran)
            run_universe(u, settings, data_dir, pool)
            holds.append(u)

    write(Path(a.out), disc, fam, frozen, base, holds)
    r = fam.result
    print(f"discovery: WF Sharpe {r['wfo_sharpe']:.2f}, DSR {r['dsr']:.2f}, PBO {r['pbo']:.2f}, "
          f"blend {r['blend_sharpe']:.2f}, median {r['median_trial_sharpe']:.2f}, grade {grade(r)}")
    print(f"frozen: {frozen}; naive best: {best}")
    s = disc.stats(frozen)
    print(f"frozen on discovery: Sharpe {s['sharpe']:.2f}, R mid {s['r_mid']:+.3f}, R net {s['r_net']:+.3f}, "
          f"{s['trades_yr']:.0f} trades/yr")
    coin = np.array(base["coin"])
    print(f"coin flips: mean {coin.mean():.2f}, beat {(coin < s['sharpe']).mean() * 100:.0f}%; fade {base['fade']:.2f}")
    for u in holds:
        if u.runs:
            h = u.stats(frozen)
            print(f"{u.name}: Sharpe {h['sharpe']:.2f}, R mid {h['r_mid']:+.3f}, R net {h['r_net']:+.3f}, "
                  f"{h['trades_yr']:.0f} trades/yr, missing {u.missing}")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
