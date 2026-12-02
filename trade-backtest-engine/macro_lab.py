#!/usr/bin/env python
"""Do macro and event filters improve the forex strategies? An honest test.

    python fetch_macro_data.py     # once: calendar and COT into data/macro
    python macro_lab.py            # writes reports/macro_filters.html

For each strategy family from strategy_lab.py the *same* grid of settings is
run without a filter and with each filter. The filters use fixed,
pre-registered settings (below), chosen from the economics before looking at
results, so they add no new knobs to tune:

* events: no entries from 60 minutes before to 60 minutes after a scheduled
  US release (jobs, CPI, retail sales, GDP, FOMC) when the pair has USD.
* events + flatten: as above, and close open trades before the event.
* carry: no trades that pay interest (rate differential against you).
* DXY trend: on dollar pairs, only trade with the 100-day dollar index trend.
* COT: no buying a currency speculators are in their top 15% long of the last
  3 years, no selling one in their bottom 15%.
* all four (events, carry, DXY, COT) together.

Every variant then gets the walk-forward, deflated Sharpe and PBO treatment
from strategy_lab.py. Two more checks answer "did the filter help?":

* **Paired difference.** Each setting is compared with itself unfiltered, so
  the luck of the setting cancels out. We report the average change in
  Sharpe, how many settings improved, and a block-bootstrap p-value for the
  average daily return difference (small = unlikely to be luck).
* **Filter as a choice.** All variants are pooled into one big family and
  walk-forward picks the setting *and* the filter on past data only. Deflated
  Sharpe is charged for every combination tried. If filters really help, this
  should beat the unfiltered walk-forward.

The daily portfolios (momentum and the carry trade) run exactly as in
strategy_lab.py, carry included; the filters zero any position they reject
before it is traded.
"""

from __future__ import annotations

import argparse
import dataclasses
import html
import sys
import time as _time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import quant_lab.forex.momentum as momentum  # noqa: E402
from backtest_report import CSS, _bars, _png, load_candles  # noqa: E402
from quant_lab.core.wfo import param_grid  # noqa: E402
from quant_lab.forex.config import get_pair  # noqa: E402
from quant_lab.forex.engine import run_backtest  # noqa: E402
from quant_lab.forex.macro import (  # noqa: E402
    CarryFilter, CotBook, CotFilter, DxyTrendFilter, EventCalendar, EventFilter, MacroFiltered, RandomFilter, RateBook,
    dxy_from_closes, mask_weights,
)
from quant_lab.forex.macro.dxy import dxy_trend  # noqa: E402
from quant_lab.forex.momentum import TRADING_DAYS, carry_trade, daily_panel, tsmom, xsmom  # noqa: E402
from quant_lab.forex.strategies import DonchianTrend, ForexHybrid, RangeReversion  # noqa: E402
from strategy_lab import BLURBS, EQ0, MAJORS, RATES, Family, _daily, _label, analyse, ann_sharpe, grade, scaled  # noqa: E402

HERE = Path(__file__).resolve().parent
VARIANTS = ["none", "events", "events+flatten", "carry", "dxy", "cot", "all"]
VARIANT_LABEL = {
    "none": "No filter", "events": "News blackout (±60 min)", "events+flatten": "News blackout + flatten before",
    "carry": "Carry (don't pay interest)", "dxy": "Dollar index trend (100d)", "cot": "COT crowding (15%)",
    "all": "All four together",
}


@dataclass
class Macro:
    calendar: EventCalendar
    rates: RateBook
    cot: CotBook
    dxy_trend: object

    def filters(self, variant: str, bar_minutes: int = 60):
        ev = EventFilter(self.calendar, 60, 60)
        evf = EventFilter(self.calendar, 60, 60, flatten_minutes=bar_minutes)
        carry, dxy, cot = CarryFilter(self.rates, 0.0), DxyTrendFilter(self.dxy_trend), CotFilter(self.cot, 0.85)
        return {"none": [], "events": [ev], "events+flatten": [evf], "carry": [carry], "dxy": [dxy],
                "cot": [cot], "all": [ev, carry, dxy, cot]}[variant]


@dataclass
class Result:
    family: str
    blurb: str
    variants: Dict[str, Family] = field(default_factory=dict)
    blocked: Dict[str, float] = field(default_factory=dict)   # share of entries vetoed
    controls: Dict[str, Family] = field(default_factory=dict)  # random filter, same share blocked
    pooled: Optional[Family] = None
    skipped: str = ""


# ------------------------------------------------------------- running ----
CONTROL_SEEDS = (1, 2, 3)


def _avg_family(fams: List[Family], name: str, blurb: str) -> Family:
    """Average several random-control runs setting by setting (less noise)."""
    out = Family(name, blurb)
    for k in fams[0].trials:
        out.trials[k] = pd.concat([f.trials[k] for f in fams], axis=1).fillna(0.0).mean(axis=1)
        out.cost_per_year[k] = float(np.mean([f.cost_per_year[k] for f in fams]))
        out.trades_per_year[k] = float(np.mean([f.trades_per_year[k] for f in fams]))
    return out


NO_SWAPS = False   # --no-swaps: zero the fixed swap table in event-driven backtests


def _pair_spec(p: str):
    spec = get_pair(p)
    return dataclasses.replace(spec, swap_long_per_100k=0.0, swap_short_per_100k=0.0) if NO_SWAPS else spec


def event_family(name, blurb, cls, grid, gran, pairs, data_dir, macro: Macro, minutes: int) -> Result:
    res = Result(name, blurb)
    bars = {}
    for p in pairs:
        try:
            bars[p] = _bars(load_candles(p, gran, data_dir), p)
        except SystemExit:
            pass
    if not bars:
        res.skipped = f"no {gran} data"
        return res

    def run(filters) -> tuple:
        fam = Family(name, blurb)
        seen = blocked = 0
        for params in param_grid(grid):
            pnl, costs, n_tr, years = [], 0.0, 0, 0.0
            for p, b in bars.items():
                strat = MacroFiltered(cls(**params), filters, pair=p)
                r = run_backtest(strat, b, _pair_spec(p), EQ0, rates=RATES)
                seen += strat.entries_seen
                blocked += sum(strat.blocked.values())
                pnl.append(_daily(r.equity))
                costs += sum(t.slippage + t.fees - t.carry for t in r.trades)
                n_tr += len(r.trades)
                years = max(years, (b[-1].ts - b[0].ts).days / 365.25)
            lab = _label(params)
            fam.trials[lab] = pd.concat(pnl, axis=1).fillna(0.0).sum(axis=1)
            fam.cost_per_year[lab] = costs / EQ0 / years * 100
            fam.trades_per_year[lab] = n_tr / years
        return fam, (blocked / seen if seen else 0.0)

    def total_trades(fam: Family) -> float:
        return float(sum(fam.trades_per_year.values()))

    for v in VARIANTS:
        t0 = _time.time()
        fam, share = run(macro.filters(v, minutes))
        fam.name = f"{name} | {VARIANT_LABEL[v]}"
        res.variants[v], res.blocked[v] = fam, share
        if v != "none":
            res.controls[v] = matched_control(
                lambda p, seed: run([RandomFilter(p, seed=seed, bucket_days=0 if v.startswith("events") else 21)])[0],
                total_trades(res.variants["none"]), total_trades(fam), share, total_trades,
                f"{name} | random control", blurb)
        print(f"  {name} [{v}]: {_time.time() - t0:.0f}s, {share:.0%} of entry signals blocked, "
              f"trades/yr {total_trades(fam):.0f} vs control {total_trades(res.controls.get(v, fam)):.0f}",
              file=sys.stderr)
    return res


def matched_control(run_random, base_trades: float, target_trades: float, p0: float, count, name, blurb) -> Family:
    """Random-filter control tuned to remove as many *trades* as the real filter.

    A random filter blocking a share p of signals does not remove a share p of
    trades (strategies re-signal, positions block new signals), so p is
    adjusted twice by the ratio of wanted to achieved trade reduction, then
    three seeds are averaged."""
    want = max(0.0, 1 - target_trades / base_trades) if base_trades else 0.0
    p = min(max(p0, want, 0.01), 0.99)
    for _ in range(2):
        got = max(1e-6, 1 - count(run_random(p, 1)) / base_trades)
        if abs(got - want) < 0.03:
            break
        p = min(max(p * want / got, 0.0), 0.99)
    fams = [run_random(p, s) for s in CONTROL_SEEDS]
    return _avg_family(fams, f"{name} ({p:.0%} of signals)", blurb)


@contextmanager
def masked_momentum(filters, store: dict):
    """Run a momentum/carry portfolio with its target weights passed through
    the filters before they are traded (carry, costs, everything else as in
    quant_lab.forex.momentum)."""
    orig = momentum._run

    def run(weights, *args, **kwargs):
        w_in = mask_weights(weights, filters) if filters else weights
        live = weights.fillna(0.0).ne(0.0)
        store["blocked"] = float((live & w_in.fillna(0.0).eq(0.0)).to_numpy().sum() / max(live.to_numpy().sum(), 1))
        return orig(w_in, *args, **kwargs)

    momentum._run = run
    try:
        yield
    finally:
        momentum._run = orig


def vector_family(name, blurb, fn: Callable, grid, panel, macro: Macro) -> Result:
    res = Result(name, blurb)
    if panel is None:
        res.skipped = "no H4 data"
        return res

    def run(filters) -> tuple:
        fam = Family(name, blurb)
        shares = []
        for params in param_grid(grid):
            store: dict = {}
            with masked_momentum(filters, store):
                net, cost, turnover = fn(panel, **params)
            shares.append(store["blocked"])
            start = net.index[0] + pd.Timedelta(days=400)
            net, cost, turnover = net[start:], cost[start:], turnover[start:]
            lab = _label(params)
            fam.trials[lab] = net
            yrs = len(net) / TRADING_DAYS
            fam.cost_per_year[lab] = cost.sum() / yrs * 100
            fam.trades_per_year[lab] = float((turnover > 1e-9).sum() / yrs)
        return fam, float(np.mean(shares))

    for v in VARIANTS:
        if v in ("events", "events+flatten"):
            continue          # daily rebalanced portfolios: an hour-long blackout doesn't apply
        filt = [f for f in macro.filters(v) if not isinstance(f, EventFilter)]
        fam, share = run(filt)
        fam.name = f"{name} | {VARIANT_LABEL[v]}"
        res.variants[v], res.blocked[v] = fam, share
        if v != "none":
            ctrl = [run([RandomFilter(share, seed=s, bucket_days=21)])[0] for s in CONTROL_SEEDS]
            res.controls[v] = _avg_family(ctrl, f"{name} | random {share:.0%}", blurb)
        print(f"  {name} [{v}]: {share:.0%} of positions blocked", file=sys.stderr)
    return res


# ----------------------------------------------------------- analysis ----
def block_bootstrap_p(diff: pd.Series, block: int = 20, n: int = 2000, seed: int = 7) -> float:
    """One-sided p-value that the mean of ``diff`` is <= 0, by a circular
    block bootstrap (keeps the day-to-day dependence in returns)."""
    x = diff.dropna().to_numpy()
    if x.size < 2 * block or x.std() == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    t, nb = x.size, int(np.ceil(x.size / block))
    centred = x - x.mean()
    means = np.empty(n)
    for k in range(n):
        starts = rng.integers(0, t, nb)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:t] % t
        means[k] = centred[idx].mean()
    return float((means >= x.mean()).mean())


def paired(base: Family, var: Family) -> dict:
    keys = [k for k in base.trials if k in var.trials]
    b = pd.DataFrame({k: base.trials[k] for k in keys}).fillna(0.0)
    v = pd.DataFrame({k: var.trials[k] for k in keys}).reindex(b.index).fillna(0.0)
    d_sharpe = np.array([ann_sharpe(v[k]) - ann_sharpe(b[k]) for k in keys])
    diff = (v - b).mean(axis=1)
    return {"d_sharpe": float(np.nanmean(d_sharpe)), "improved": float(np.mean(d_sharpe > 0)),
            "ret_diff_ann": float(diff.mean() * TRADING_DAYS * 100), "p": block_bootstrap_p(diff)}


def analyse_result(res: Result) -> None:
    if res.skipped:
        return
    pooled = Family(f"{res.family} | filter chosen by walk-forward", res.blurb)
    for v, fam in res.variants.items():
        analyse(fam)
        if v != "none":
            fam.result["paired"] = paired(res.variants["none"], fam)
            fam.result["vs_random"] = paired(res.controls[v], fam)
        for k, s in fam.trials.items():
            key = f"[{v}] {k}"
            pooled.trials[key] = s
            pooled.cost_per_year[key] = fam.cost_per_year[k]
            pooled.trades_per_year[key] = fam.trades_per_year[k]
    analyse(pooled)
    res.pooled = pooled


def verdict(res: Result) -> str:
    """A filter counts as helping only if it beats the *random* filter that
    blocks the same share of trades (p < 0.05), not just the unfiltered run."""
    base = res.variants["none"].result
    best_v, best = None, None
    for v, fam in res.variants.items():
        if v == "none":
            continue
        pr = fam.result["vs_random"]
        if pr["p"] < 0.05 and pr["d_sharpe"] > 0 and (best is None or pr["d_sharpe"] > best["d_sharpe"]):
            best_v, best = v, pr
    pool = res.pooled.result
    txt = f"Unfiltered walk-forward Sharpe {base['wfo_sharpe']:.2f} ({grade(base)}). "
    if best_v:
        fr = res.variants[best_v].result
        txt += (f"<b>{VARIANT_LABEL[best_v]}</b> beat a random filter that blocks as many trades: Sharpe "
                f"{best['d_sharpe']:+.2f} on average across settings, {best['improved']:.0%} of settings better, "
                f"p = {best['p']:.3f}; its walk-forward Sharpe is {fr['wfo_sharpe']:.2f} ({grade(fr)}). ")
    else:
        txt += ("No filter beat a random filter that blocks as many trades (no p-value below 0.05), so any "
                "improvement here comes from trading less, not from avoiding bad trades. ")
    txt += (f"Letting walk-forward choose the filter too gives Sharpe {pool['wfo_sharpe']:.2f} "
            f"(deflated Sharpe {pool['dsr']:.2f}, PBO {pool['pbo']:.2f}, {pool['trials']} combinations), "
            f"graded <b>{grade(pool)}</b>.")
    return txt


# -------------------------------------------------------------- report ----
def _row(label: str, r: dict, blocked: Optional[float]) -> str:
    pr, rr = r.get("paired"), r.get("vs_random")
    pcols = ("<td>—</td><td>—</td><td>—</td><td>—</td>" if pr is None else
             f"<td>{pr['d_sharpe']:+.2f}</td><td>{rr['d_sharpe']:+.2f}</td><td>{rr['improved']:.0%}</td>"
             f"<td>{rr['p']:.3f}</td>")
    bl = "—" if blocked is None else f"{blocked:.0%}"
    return (f"<tr><th>{html.escape(label)}</th><td><b>{grade(r)}</b></td><td>{r['wfo_sharpe']:.2f}</td>"
            f"<td>{r['wfo_ret_10vol']:+.1f}%</td><td>{r['median_trial_sharpe']:.2f}</td><td>{r['dsr']:.2f}</td>"
            f"<td>{r['pbo']:.2f}</td><td>{r['trades_per_year']:.0f}</td><td>{bl}</td>{pcols}</tr>")


HEAD = ("<thead><tr><th>Variant</th><th>Grade</th><th>WF Sharpe</th><th>WF return / yr at 10% vol</th>"
        "<th>Median setting Sharpe</th><th>Deflated Sharpe</th><th>PBO</th><th>Trades / yr</th>"
        "<th>Signals blocked</th><th>Δ Sharpe vs no filter</th><th>Δ Sharpe vs random filter</th>"
        "<th>Settings better than random</th><th>p-value vs random</th></tr></thead>")


def write(results: List[Result], macro_note: str, path: Path) -> None:
    sections, summary = "", ""
    for res in results:
        sections += f"<h2>{html.escape(res.family)}</h2><p>{res.blurb}</p>"
        if res.skipped:
            sections += f"<p class=mut>Skipped: {html.escape(res.skipped)}</p>"
            continue
        rows = "".join(_row(VARIANT_LABEL[v], f.result, res.blocked.get(v)) for v, f in res.variants.items())
        rows += _row("Filter chosen by walk-forward", res.pooled.result, None)
        v_txt = verdict(res)
        summary += f"<li><b>{html.escape(res.family)}</b>: {v_txt}</li>"
        fig, ax = plt.subplots(figsize=(10, 3.6))
        for v, f in res.variants.items():
            eq = scaled(f.result["wfo"]).cumsum() * 100
            ax.plot(eq.index, eq.values, lw=1.6 if v == "none" else 1.0,
                    color="black" if v == "none" else None, label=VARIANT_LABEL[v])
        ax.axhline(0, color="grey", lw=0.6)
        ax.set_ylabel("Cum. return %, 10% vol"), ax.grid(alpha=0.3), ax.legend(fontsize=7, ncol=2)
        ax.set_title("Walk-forward (unseen data), each variant")
        sections += (f"<div class='card verdict'>{v_txt}</div><table>{HEAD}<tbody>{rows}</tbody></table>"
                     f"<img alt='walk-forward by variant' src='{_png(fig)}'>")
    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content='width=device-width,initial-scale=1'><title>Macro filters</title>
<style>{CSS}</style></head><body><main>
<h1>Do macro and event filters help?</h1>
<p class=mut>Generated {date.today():%d %b %Y}. OANDA bid/ask candles; macro data point in time. {macro_note}</p>
<div class='card verdict'><ul>{summary}</ul></div>
<h2>How to read this</h2>
<p>Each strategy is run with the same settings grid, once per filter. <b>WF Sharpe</b>, <b>deflated Sharpe</b> and
<b>PBO</b> mean the same as in the strategy comparison report.
<b>Signals blocked</b> is the share of entry signals (or, for the portfolios, positions) the filter vetoed.</p>
<p>The last four columns ask whether the filter helped. Every setting is compared with <i>itself</i>, so the luck
of the setting cancels. <b>Δ Sharpe vs no filter</b> is the raw change. But any filter that removes trades
moves a losing strategy towards zero just by trading less, so the fair comparison is a <b>random filter</b> that
blocks the same share of signals (three random runs, averaged). <b>Δ Sharpe vs random</b>, the share of
<b>settings better than random</b> and the <b>p-value</b> (block bootstrap of the daily return difference; the
chance of an edge this large if the filter knew nothing) measure what the filter's information adds. Below 0.05 is
the usual bar, but with six filters per strategy about one in four strategies would pass once by luck, so look for
p well below that and for the same filter helping in more than one strategy.</p>
<p><b>Filter chosen by walk-forward</b> pools every setting and every filter and lets
walk-forward pick both on past data only, charging deflated Sharpe for all of them.</p>
<p><b>Filters are not edges.</b> A filter can only remove trades. It helps when the trades it removes were worse
than average. If the underlying strategy has no edge, a filter cannot create one; at best it cuts costs and
drawdowns.</p>
{sections}
<h2>Caveats</h2>
<ul>
<li>The calendar holds US releases only (jobs, CPI, retail sales, GDP, FOMC). ECB, BoE, BoJ and other central banks
are not in it yet, so EUR/JPY is never blocked and euro or sterling news is not avoided.</li>
<li>CPI dates include the February seasonal-revision days, which block a few extra hours a year.</li>
<li>Rates are BIS monthly policy rates, usable from the start of the next month (as in strategy_lab.py). A rate
change mid-month shows up late, which errs safe.</li>
<li>COT reports are treated as usable one week after their Tuesday date, and later during the 2013, 2018-19 and
2025 shutdowns.</li>
<li>Event-driven strategies (Donchian, range reversion, hybrid) still book swaps from one fixed table (2026 broker
rates) for the whole history, as in strategy_lab.py. Part of the carry filter's benefit there is avoiding those
modelled swaps, which overstate costs in the low-rate years. Rerun with <code>--no-swaps</code> to see the effect without
them (for Donchian the carry filter's gain roughly halves and stops being significant).</li>
</ul>
</main></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")


def load_macro(macro_dir: Path, panel) -> Macro:
    missing = [f for f in ("calendar.csv", "cot_tff.csv") if not (macro_dir / f).exists()]
    if missing:
        raise SystemExit(f"{missing} not in {macro_dir}. Run: python fetch_macro_data.py")
    if panel is None:
        raise SystemExit("need H4 candles for the majors (to build the dollar index)")
    dxy = dxy_from_closes(panel["close"])
    return Macro(EventCalendar.from_csv(macro_dir / "calendar.csv").filter(("high",)),
                 RateBook.bis(),
                 CotBook.from_csv(macro_dir / "cot_tff.csv", lookback=156),
                 dxy_trend(dxy, 100))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(HERE / "data" / "oanda"))
    ap.add_argument("--macro-dir", default=str(HERE / "data" / "macro"))
    ap.add_argument("--only", default="", help="comma list of: hybrid,donchian,range,tsmom,xsmom,carry")
    ap.add_argument("--out", default=str(HERE / "reports" / "macro_filters.html"))
    ap.add_argument("--no-swaps", action="store_true",
                    help="zero the swap table for event-driven strategies (checks how much of the carry "
                         "filter's effect is just avoiding modelled swaps)")
    a = ap.parse_args(argv)
    global NO_SWAPS
    NO_SWAPS = a.no_swaps
    d = Path(a.data_dir)
    only = {x.strip() for x in a.only.split(",") if x.strip()}
    want = lambda k: not only or k in only  # noqa: E731

    h4 = {}
    for p in MAJORS:
        try:
            h4[p] = load_candles(p, "H4", d)
        except SystemExit:
            pass
    panel = daily_panel(h4) if h4 else None
    macro = load_macro(Path(a.macro_dir), panel)
    note = (f"{len(macro.calendar)} scheduled US events, "
            f"rates for {', '.join(sorted(macro.rates.rates))}, COT for {', '.join(sorted(macro.cot.index))}.")

    results: List[Result] = []
    if want("carry"):
        results.append(vector_family("Carry trade (daily, 7 currencies)", BLURBS["carry"], carry_trade,
                                     {"n": [1, 2], "rebalance": [5, 21], "mom_filter": [0, 63]}, panel, macro))
    if want("donchian"):
        results.append(event_family("Donchian trend following (4H, 7 pairs)", BLURBS["donchian"], DonchianTrend,
                                    {"entry_channel": [20, 55], "atr_stop": [2.0, 3.0], "signal_minutes": [240, 1440]},
                                    "H4", MAJORS, d, macro, 240))
    if want("range"):
        results.append(event_family("Range mean reversion (1H, 7 pairs)", BLURBS["range"], RangeReversion,
                                    {"period": [20, 50], "z_entry": [2.0, 2.5], "adx_max": [20.0, 25.0]},
                                    "H1", MAJORS, d, macro, 60))
    if want("hybrid"):
        results.append(event_family("Hybrid, the live bot (15m, EUR/USD)", BLURBS["hybrid"], ForexHybrid,
                                    {"adx_trend": [20.0, 26.0], "atr_pct_low": [0.4, 0.6]}, "M15", ["EUR_USD"],
                                    d, macro, 15))
    if want("tsmom"):
        results.append(vector_family("Time-series momentum (daily, 7 pairs)", BLURBS["tsmom"], tsmom,
                                     {"lookback": [21, 63, 126, 252], "rebalance": [5, 21]}, panel, macro))
    if want("xsmom"):
        results.append(vector_family("Cross-currency momentum (daily, 7 currencies)", BLURBS["xsmom"], xsmom,
                                     {"lookback": [21, 63, 126, 252], "n": [1, 2]}, panel, macro))
    for res in results:
        analyse_result(res)
        if not res.skipped:
            print(f"{res.family}: {verdict(res)}", file=sys.stderr)
    write(results, note, Path(a.out))
    print(f"report: {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
