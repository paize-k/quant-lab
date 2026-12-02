#!/usr/bin/env python
"""Test every forex strategy family the same way and rank them in one HTML
report, with overfitting checks.

    python strategy_lab.py

Needs the downloaded candles (see fetch_forex_history.py): H4 and H1 for the
seven majors, M15 for EUR_USD. A family whose data is missing is skipped and
listed as such. Writes reports/strategy_comparison.html.

For every family a small grid of settings is run over the whole history,
giving one daily return series per setting (the "trials"). From those:

* **Naive best**: the setting with the best full-period Sharpe. This is what
  you get by eyeballing backtests, and it is flattered by hindsight.
* **Walk-forward**: anchored, 5 folds. At each fold the setting is picked on
  the past only and scored on the year after it. Only those unseen years are
  stitched together. This is the headline number.
* **Deflated Sharpe** of the naive best, given how many settings were tried.
* **PBO**: how often the in-sample winner ends up in the bottom half out of
  sample (combinatorially symmetric cross-validation, 10 blocks).

Families differ in volatility, so walk-forward returns and drawdowns are also
shown rescaled to 10% annual volatility, which makes them comparable.
"""

from __future__ import annotations

import argparse
import html
import sys
import time as _time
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

from backtest_report import CSS, _bars, _png, load_candles  # noqa: E402
from quant_lab.core.overfit import deflated_sharpe, pbo  # noqa: E402
from quant_lab.core.wfo import param_grid  # noqa: E402
from quant_lab.forex.config import get_pair  # noqa: E402
from quant_lab.forex.engine import run_backtest  # noqa: E402
from quant_lab.forex.momentum import TRADING_DAYS, carry_trade, daily_panel, tsmom, xsmom  # noqa: E402
from quant_lab.forex.strategies import DonchianTrend, ForexHybrid, RangeReversion  # noqa: E402

HERE = Path(__file__).resolve().parent
MAJORS = ["EUR_USD", "GBP_USD", "AUD_USD", "USD_JPY", "USD_CHF", "USD_CAD", "EUR_JPY"]
GOLD = "XAU_USD"
CROSSES = ["EUR_GBP", "AUD_NZD", "EUR_CHF", "AUD_CAD"]
# Fixed conversion rates for valuing cross-pair P&L and margin in USD (rough
# 2016-2026 averages). They only scale position sizes; risk per trade is
# still set from the stop.
RATES = {"XAU_USD": 1800.0, "USD_JPY": 130.0, "EUR_USD": 1.12, "GBP_USD": 1.28, "AUD_USD": 0.70, "NZD_USD": 0.64,
         "USD_CHF": 0.93, "USD_CAD": 1.32}
EQ0 = 100_000.0


@dataclass
class Family:
    name: str
    blurb: str
    trials: Dict[str, pd.Series] = field(default_factory=dict)       # daily net return per setting
    cost_per_year: Dict[str, float] = field(default_factory=dict)    # % of equity
    trades_per_year: Dict[str, float] = field(default_factory=dict)
    skipped: str = ""
    result: dict = field(default_factory=dict)


# ------------------------------------------------------------ helpers ----
def _daily(eq: pd.Series) -> pd.Series:
    d = eq.resample("1D", label="right", closed="right").last().ffill()
    d = d[d.index.dayofweek.isin([1, 2, 3, 4, 5])]  # same trading-day rows as momentum.daily_panel
    return d.diff().fillna(d.iloc[0] - EQ0) / EQ0


def _label(params: dict) -> str:
    return ", ".join(f"{k}={v}" for k, v in params.items())


def event_family(name: str, blurb: str, cls, grid: dict, gran: str, pairs: List[str], data_dir: Path,
                 fixed: Optional[dict] = None) -> Family:
    fam = Family(name, blurb)
    frames = {}
    for p in pairs:
        try:
            frames[p] = load_candles(p, gran, data_dir)
        except SystemExit:
            pass
    if not frames:
        fam.skipped = f"no {gran} data (run fetch_forex_history.py --granularity {gran})"
        return fam
    bars = {p: _bars(df, p) for p, df in frames.items()}
    for params in param_grid(grid):
        t0 = _time.time()
        pnl, costs, n_tr, years = [], 0.0, 0, 0.0
        for p, b in bars.items():
            res = run_backtest(cls(**(fixed or {}), **params), b, get_pair(p), EQ0, rates=RATES)
            pnl.append(_daily(res.equity))
            costs += sum(t.slippage + t.fees - t.carry for t in res.trades)
            n_tr += len(res.trades)
            years = max(years, (b[-1].ts - b[0].ts).days / 365.25)
        lab = _label(params)
        fam.trials[lab] = pd.concat(pnl, axis=1).fillna(0.0).sum(axis=1)
        fam.cost_per_year[lab] = costs / EQ0 / years * 100
        fam.trades_per_year[lab] = n_tr / years
        print(f"  {name} [{lab}]: {n_tr} trades ({_time.time() - t0:.0f}s)", file=sys.stderr)
    return fam


def vector_family(name: str, blurb: str, fn: Callable, grid: dict, panel) -> Family:
    fam = Family(name, blurb)
    if panel is None:
        fam.skipped = "no H4 data"
        return fam
    for params in param_grid(grid):
        net, cost, turnover = fn(panel, **params)
        start = net.index[0] + pd.Timedelta(days=400)        # skip the warm-up year
        net, cost, turnover = net[start:], cost[start:], turnover[start:]
        lab = _label(params)
        fam.trials[lab] = net
        years = len(net) / TRADING_DAYS
        fam.cost_per_year[lab] = cost.sum() / years * 100
        fam.trades_per_year[lab] = float((turnover > 1e-9).sum() / years)  # rebalances that traded
    return fam


# ----------------------------------------------------------- analysis ----
def ann_sharpe(r: pd.Series) -> float:
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else float("nan")


def max_dd(r: pd.Series) -> float:
    eq = (1 + r).cumprod()
    return float((1 - eq / eq.cummax()).max() * 100)


def scaled(r: pd.Series, vol: float = 0.10) -> pd.Series:
    sd = r.std(ddof=1) * np.sqrt(TRADING_DAYS)
    return r * (vol / sd) if sd > 0 else r


def walk_forward(m: pd.DataFrame, folds: int = 5, train_fraction: float = 0.5):
    """Anchored: train on everything before each test year, pick the best
    Sharpe, score it on the test block only."""
    seg = len(m) // folds
    parts, picks = [], []
    for k in range(folds):
        s0, s1 = k * seg, (k + 1) * seg if k < folds - 1 else len(m)
        split = s0 + int((s1 - s0) * train_fraction)
        train, test = m.iloc[:split], m.iloc[split:s1]
        sr = train.mean() / train.std(ddof=1).replace(0, np.nan)
        best = sr.idxmax() if sr.notna().any() else m.columns[0]
        parts.append(test[best])
        picks.append((test.index[0], test.index[-1], best))
    return pd.concat(parts), picks


def analyse(fam: Family) -> None:
    m = pd.DataFrame(fam.trials).fillna(0.0)
    m = m.loc[m.abs().sum(axis=1).cumsum() > 0]  # drop leading all-zero warm-up days
    per_period = m.mean() / m.std(ddof=1).replace(0, np.nan)
    best = per_period.idxmax()
    oos, picks = walk_forward(m)
    ds = deflated_sharpe(m[best].values, per_period.values)
    years = len(oos) / TRADING_DAYS
    fam.result = {
        "trials": m.shape[1], "years": len(m) / TRADING_DAYS, "naive_best": best,
        "naive_sharpe": ann_sharpe(m[best]), "dsr": ds.probability, "pbo": pbo(m),
        "wfo": oos, "wfo_sharpe": ann_sharpe(oos), "wfo_return_ann": float(oos.sum() / years * 100),
        "wfo_dd": max_dd(oos), "wfo_dd_10vol": max_dd(scaled(oos)),
        "wfo_ret_10vol": float(scaled(oos).mean() * TRADING_DAYS * 100),
        "picks": picks, "cost_per_year": fam.cost_per_year[best], "trades_per_year": fam.trades_per_year[best],
        "median_trial_sharpe": float(np.nanmedian([ann_sharpe(m[c]) for c in m])),
        # no selection at all: run every setting with an equal share of the risk
        "blend_sharpe": ann_sharpe(m.mean(axis=1)),
    }


def grade(r: dict) -> str:
    if r["wfo_sharpe"] > 0.5 and r["dsr"] > 0.9 and r["pbo"] < 0.3:
        return "Credible"
    if r["wfo_sharpe"] > 0.3 and r["pbo"] < 0.5:
        return "Promising"
    if r["wfo_sharpe"] > 0:
        return "Weak"
    return "No edge"


# -------------------------------------------------------------- report ----
def write(fams: List[Family], path: Path) -> None:
    done = sorted([f for f in fams if f.result], key=lambda f: -f.result["wfo_sharpe"])
    rows = ""
    for i, f in enumerate(done, 1):
        r = f.result
        rows += (f"<tr><th>{i}. {html.escape(f.name)}</th><td><b>{grade(r)}</b></td>"
                 f"<td>{r['wfo_sharpe']:.2f}</td><td>{r['wfo_ret_10vol']:+.1f}%</td><td>{r['wfo_dd_10vol']:.1f}%</td>"
                 f"<td>{r['naive_sharpe']:.2f}</td><td>{r['median_trial_sharpe']:.2f}</td><td>{r['blend_sharpe']:.2f}</td>"
                 f"<td>{r['dsr']:.2f}</td><td>{r['pbo']:.2f}</td><td>{r['cost_per_year']:.1f}%</td>"
                 f"<td>{r['trades_per_year']:.0f}</td><td>{r['trials']}</td><td>{r['years']:.1f}</td></tr>")
    table = ("<table><thead><tr><th>Strategy</th><th>Grade</th><th>Walk-forward Sharpe</th>"
             "<th>WF return / yr at 10% vol</th><th>WF max DD at 10% vol</th><th>Naive best Sharpe</th>"
             "<th>Median setting Sharpe</th><th>All-settings blend Sharpe</th><th>Deflated Sharpe (P real)</th><th>PBO</th>"
             "<th>Costs / yr (% equity)</th><th>Trades / yr</th><th>Settings tried</th><th>Years</th>"
             f"</tr></thead><tbody>{rows}</tbody></table>")

    fig, ax = plt.subplots(figsize=(10, 4.2))
    for f in done:
        eq = scaled(f.result["wfo"]).cumsum() * 100
        ax.plot(eq.index, eq.values, label=f.name, lw=1.2)
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_ylabel("Cumulative return %, scaled to 10% vol"), ax.grid(alpha=0.3), ax.legend(fontsize=8)
    ax.set_title("Walk-forward, unseen data only")
    chart = _png(fig)

    details = ""
    for f in fams:
        details += f"<h3>{html.escape(f.name)}</h3><p>{f.blurb}</p>"
        if f.skipped:
            details += f"<p class=mut>Skipped: {html.escape(f.skipped)}</p>"
            continue
        r = f.result
        picks = "".join(f"<tr><td>{a:%Y-%m-%d}</td><td>{b:%Y-%m-%d}</td><td style='text-align:left'>{html.escape(p)}</td></tr>"
                        for a, b, p in r["picks"])
        trials = "".join(f"<tr><td style='text-align:left'>{html.escape(k)}</td><td>{ann_sharpe(v):.2f}</td>"
                         f"<td>{f.cost_per_year[k]:.1f}%</td><td>{f.trades_per_year[k]:.0f}</td></tr>"
                         for k, v in f.trials.items())
        details += ("<p class=mut>Setting picked by walk-forward for each test window:</p>"
                    f"<table><thead><tr><th>test from</th><th>to</th><th style='text-align:left'>setting</th></tr></thead>{picks}</table>"
                    "<p class=mut>Every setting tried, full period (in-sample):</p>"
                    f"<table><thead><tr><th style='text-align:left'>setting</th><th>Sharpe</th><th>costs/yr</th><th>trades/yr</th></tr></thead>{trials}</table>")

    best = done[0] if done else None
    lead = ""
    if best:
        g = grade(best.result)
        lead = (f"Top of the table on unseen data: <b>{html.escape(best.name)}</b> "
                f"(walk-forward Sharpe {best.result['wfo_sharpe']:.2f}, graded <b>{g}</b>). ")
        if g not in ("Credible",):
            lead += ("Nothing here clears the bar for real money (walk-forward Sharpe above 0.5, deflated Sharpe "
                     "above 0.9 and PBO below 0.3). ")
    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content='width=device-width,initial-scale=1'><title>Strategy comparison</title>
<style>{CSS}</style></head><body><main>
<h1>Forex strategy comparison</h1>
<p class=mut>Generated {date.today():%d %b %Y}. OANDA bid/ask candles. Ranked by walk-forward Sharpe (unseen data).</p>
<div class='card verdict'>{lead}</div>
{table}
<img alt='walk-forward equity' src='{chart}'>
<h2>How to read the columns</h2>
<p><b>Walk-forward Sharpe</b> is the honest number: settings chosen on the past, scored on the next year.
Above 0.5 is decent for a single forex strategy after costs. Above 1 is rare and should make you suspicious.</p>
<p><b>Naive best Sharpe</b> is the best setting with hindsight. The gap between it and the walk-forward number
shows how much hindsight flattered it.</p>
<p><b>Median setting Sharpe</b>: if only one or two settings work and the rest lose, the edge is fragile.
A real effect tends to work across a range of nearby settings.</p>
<p><b>All-settings blend Sharpe</b>: run every setting at once, each with an equal slice of the risk, so nothing
is picked. It can't be overfitted by choosing settings, so if it's clearly positive while walk-forward isn't, the
idea may work but picking one setting is the weak point.</p>
<p><b>Deflated Sharpe</b> is the probability that the naive best is better than the luckiest of the same number
of strategies with no edge. Below 0.5: what luck alone would give you. Above 0.95: hard to explain by luck.</p>
<p><b>PBO</b> (probability of backtest overfitting): how often the setting that looked best on one half of the
history ended up in the bottom half on the other. 0.5 means choosing by backtest is a coin flip.</p>
<p><b>At 10% vol</b>: each strategy is resized to the same risk (10% annual volatility), so returns and drawdowns
can be compared fairly.</p>
<p><b>Caveats.</b> The hybrid has 2 years of data and the others have about 10, so its numbers are less certain.
Swaps: trend following and mean reversion use one fixed swap table for the whole history (crosses: none).
The three portfolio strategies (momentum, carry) earn or pay the real central-bank rate difference each night
(BIS policy rates lagged one month) minus a 1% a year broker financing markup. That markup is an assumption: check
your broker's actual financing charge. Event-driven strategies size each pair at 0.5% risk on a shared $100k, and the per-currency exposure cap
the live bot uses isn't applied.</p>
<h2>Each strategy</h2>{details}
</main></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")


BLURBS = {
    "hybrid": "The live bot: regime-switching mix of a London/NY breakout, a trend pullback and Asian-range fading, "
              "on 15-minute candles. Lots of moving parts and short holding times, so costs bite hard.",
    "donchian": "Buy a breakout above the N-day high in the direction of the 100-day trend, ATR stop, trailing exit "
                "channel, no target. Few trades, wide stops, so costs are small. Relies on currencies trending for weeks.",
    "range": "On 1-hour candles, when ADX says there is no trend, fade a close more than z standard deviations from "
             "the 20-50 hour average and aim for the average. Wins often but small, so the spread matters a lot.",
    "tsmom": "Every pair (and gold, when downloaded) is held long if it is up over the lookback, short if down, sized to equal volatility, "
             "rebalanced weekly or monthly. The textbook diversified trend portfolio.",
    "carry": "Buy the currencies with the highest central-bank interest rates and sell the lowest, earning the rate "
             "difference every night (BIS policy rates, lagged a month; 1% a year broker financing markup charged on "
             "the notional). Optionally skip a leg that is already moving against you.",
    "gold": "Donchian trend following on spot gold alone. Gold has had long, strong trends (2019-20, 2024-26) "
            "driven by real interest rates, the dollar and central-bank buying, so it is the classic trend market. "
            "One market means fewer trades and more luck in the result.",
    "gold_range": "Hourly mean reversion on gold, as a contrast: if gold mostly trends, fading its stretches should fail.",
    "range_x": "The same hourly mean-reversion rules on crosses between neighbouring economies (EUR/GBP, AUD/NZD, "
               "EUR/CHF, AUD/CAD), which have long range-bound spells because the two economies move together.",
    "xsmom": "Rank the 7 currencies by their return against USD over the lookback. Buy the strongest, sell the "
             "weakest. Bets on relative strength persisting, not on direction.",
}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(HERE / "data" / "oanda"))
    ap.add_argument("--only", default="", help="comma list of: hybrid,donchian,gold,range,range_x,tsmom,xsmom,carry")
    ap.add_argument("--out", default=str(HERE / "reports" / "strategy_comparison.html"))
    a = ap.parse_args(argv)
    d = Path(a.data_dir)
    only = {x.strip() for x in a.only.split(",") if x.strip()}
    want = lambda k: not only or k in only  # noqa: E731

    h4 = {}
    for p in MAJORS + [GOLD]:
        try:
            h4[p] = load_candles(p, "H4", d)
        except SystemExit:
            pass
    panel = daily_panel(h4) if h4 else None

    fams: List[Family] = []
    if want("tsmom"):
        print("time-series momentum", file=sys.stderr)
        fams.append(vector_family("Time-series momentum (daily, majors + gold)", BLURBS["tsmom"], tsmom,
                                  {"lookback": [21, 63, 126, 252], "rebalance": [5, 21]}, panel))
    if want("xsmom"):
        print("cross-currency momentum", file=sys.stderr)
        fams.append(vector_family("Cross-currency momentum (daily, 7 currencies)", BLURBS["xsmom"], xsmom,
                                  {"lookback": [21, 63, 126, 252], "n": [1, 2]}, panel))
    if want("carry"):
        print("carry", file=sys.stderr)
        fams.append(vector_family("Carry trade (daily, 7 currencies)", BLURBS["carry"], carry_trade,
                                  {"n": [1, 2], "rebalance": [5, 21], "mom_filter": [0, 63]}, panel))
    if want("donchian"):
        print("donchian trend", file=sys.stderr)
        fams.append(event_family("Donchian trend following (daily/4H, 7 pairs)", BLURBS["donchian"], DonchianTrend,
                                 {"entry_channel": [20, 55], "atr_stop": [2.0, 3.0], "signal_minutes": [240, 1440]},
                                 "H4", MAJORS, d))
    if want("gold"):
        print("gold trend", file=sys.stderr)
        if panel is not None and GOLD in panel["close"]:
            g = panel["close"][GOLD].pct_change().dropna()
            BLURBS["gold"] += (f" Benchmark: simply buying and holding gold over the same period had a Sharpe of "
                               f"{ann_sharpe(g):.2f}.")
        fams.append(event_family("Gold trend following (XAU/USD, daily/4H)", BLURBS["gold"], DonchianTrend,
                                 {"entry_channel": [20, 55], "atr_stop": [2.0, 3.0], "signal_minutes": [240, 1440]},
                                 "H4", [GOLD], d))
        fams.append(event_family("Gold range mean reversion (XAU/USD, 1H)", BLURBS["gold_range"], RangeReversion,
                                 {"period": [20, 50], "z_entry": [2.0, 2.5], "adx_max": [20.0, 25.0]},
                                 "H1", [GOLD], d))
    if want("range"):
        print("range reversion", file=sys.stderr)
        fams.append(event_family("Range mean reversion (1H, 7 pairs)", BLURBS["range"], RangeReversion,
                                 {"period": [20, 50], "z_entry": [2.0, 2.5], "adx_max": [20.0, 25.0]},
                                 "H1", MAJORS, d))
    if want("range_x"):
        print("range reversion on crosses", file=sys.stderr)
        fams.append(event_family("Range mean reversion on crosses (1H, 4 crosses)", BLURBS["range_x"],
                                 RangeReversion, {"period": [20, 50], "z_entry": [2.0, 2.5], "adx_max": [20.0, 25.0]},
                                 "H1", CROSSES, d))
    if want("hybrid"):
        print("hybrid", file=sys.stderr)
        fams.append(event_family("Hybrid, the live bot (15m, EUR/USD)", BLURBS["hybrid"], ForexHybrid,
                                 {"adx_trend": [20.0, 26.0], "atr_pct_low": [0.4, 0.6]}, "M15", ["EUR_USD"], d))
    for f in fams:
        if not f.skipped:
            analyse(f)
            r = f.result
            print(f"{f.name}: WF Sharpe {r['wfo_sharpe']:.2f}, naive {r['naive_sharpe']:.2f}, "
                  f"blend {r['blend_sharpe']:.2f}, DSR {r['dsr']:.2f}, "
                  f"PBO {r['pbo']:.2f}, grade {grade(r)}", file=sys.stderr)
        else:
            print(f"{f.name}: skipped ({f.skipped})", file=sys.stderr)
    write(fams, Path(a.out))
    print(f"report: {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
