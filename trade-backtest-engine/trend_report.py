#!/usr/bin/env python
"""Backtest slow Donchian trend following across forex pairs and write an
HTML report you can open in a browser.

1. Download 4-hour candles once (read-only, safe while the bot runs):

       python fetch_forex_history.py --pairs EUR_USD,GBP_USD,AUD_USD,USD_JPY,USD_CHF,USD_CAD,EUR_JPY --granularity H4 --days 3650

2. Build the report:

       python trend_report.py

   It prints the path, e.g. reports\\trend_H4.html. Double-click it.

Per pair it runs daily signals and 4H signals with default settings, the
daily version before costs and with the spread x1.5, and a walk-forward
that re-picks channel length, stop width and signal timeframe on the past
only. The pairs are then added together as one portfolio (P&L of each
pair's trades summed by exit time; the per-currency exposure cap the live
bot applies is not modelled here, so the combined drawdown is optimistic).
``--synthetic DAYS`` checks the plumbing on made-up prices.
"""

from __future__ import annotations

import argparse
import html
import sys
from datetime import date
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest_report import (  # noqa: E402
    CSS, TFRun, Variant, _bars, _table, _wfo_table, chart_costs, chart_drawdown, chart_equity,
    chart_mc, chart_wfo, load_candles, stats, with_spread,
)
from quant_lab.core.engine import BacktestResult  # noqa: E402
from quant_lab.core.metrics import tear_sheet  # noqa: E402
from quant_lab.core.monte_carlo import reshuffle  # noqa: E402
from quant_lab.core.wfo import walk_forward  # noqa: E402
from quant_lab.forex.config import get_pair  # noqa: E402
from quant_lab.forex.engine import run_backtest  # noqa: E402
from quant_lab.forex.strategies import DonchianTrend  # noqa: E402

HERE = Path(__file__).resolve().parent
MAJORS = "EUR_USD,GBP_USD,AUD_USD,USD_JPY,USD_CHF,USD_CAD,EUR_JPY"
SPACE = {"entry_channel": [20, 55], "atr_stop": [2.0, 3.0], "signal_minutes": [240, 1440]}
RATES = {"USD_JPY": 150.0}  # converts JPY P&L on EUR/JPY to USD (approximate, fixed)


def run_pair(pair: str, df: pd.DataFrame, a) -> TFRun:
    spec = get_pair(pair)
    bars = _bars(df, pair)
    tr = TFRun(pair, bars, median_spread_pips=float(((df["ask_close"] - df["bid_close"]) / spec.pip_size).median()))

    def run(strat, b, eq):
        return run_backtest(strat, b, spec, eq, rates=RATES)

    def add(key, label, strat, b):
        res = run(strat, b, a.equity)
        tr.variants[key] = Variant(label, pair, res, reshuffle([t.net_pnl for t in res.trades], a.equity,
                                                               runs=a.mc_runs))
        print(f"  {label}: {len(res.trades)} trades, net {tear_sheet(res)['Net PnL']:,.0f}", file=sys.stderr)

    add("live", f"{pair} daily signals", DonchianTrend(), bars)
    add("h4", f"{pair} 4H signals", DonchianTrend(signal_minutes=240), bars)
    add("nocost", f"{pair} daily, before costs", DonchianTrend(), _bars(with_spread(df, 0.0), pair))
    add("stress", f"{pair} daily, spread x1.5", DonchianTrend(), _bars(with_spread(df, 1.5), pair))
    if a.wfo_folds:
        tr.wfo = walk_forward(DonchianTrend, SPACE, bars, run, n_folds=a.wfo_folds, train_fraction=0.5,
                              anchored=True, initial_equity=a.equity, min_trades=5)
        tr.wfo_mc = reshuffle([t.net_pnl for t in tr.wfo.oos_trades], a.equity, runs=a.mc_runs)
        print(f"  {pair} walk-forward: {len(tr.wfo.oos_trades)} OOS trades", file=sys.stderr)
    return tr


def portfolio(trades, equity0: float, label: str, mc_runs: int) -> Variant:
    """Sum every pair's trades into one account, booked at exit time."""
    trades = sorted(trades, key=lambda t: t.exit_ts)
    if trades:
        eq = pd.Series(equity0 + np.cumsum([t.net_pnl for t in trades]),
                       index=pd.DatetimeIndex([t.exit_ts for t in trades]))
        eq = eq.groupby(level=0).last()
    else:
        eq = pd.Series([equity0], dtype=float)
    return Variant(label, "portfolio", BacktestResult(eq, trades, equity0, label),
                   reshuffle([t.net_pnl for t in trades], equity0, runs=mc_runs))


THEORY = """
<p><b>Why trends exist in currencies.</b> Exchange rates are pushed by slow forces: central banks raise or cut
rates over months, and big players (pension funds, corporates, reserve managers) rebalance gradually rather than
all at once. News also gets absorbed slowly. So once a currency starts moving for a real reason, it tends to keep
going for weeks. Trend following doesn't predict anything. It waits until a move has already started, gets on,
and stays on until the move stops.</p>
<p><b>The rules.</b> Buy when the daily close breaks above the highest high of the last 20 days (sell on a break
below the 20-day low), but only in the direction of the 100-day average. The first stop is 2 ATR away. After
that the stop trails to the lowest low of the last 10 days and never moves back. There is no profit target.</p>
<p><b>What it feels like.</b> It wins only 30-40% of the time. Most trades are small losses when a breakout
fails. A few trades catch a big trend and make 3R to 10R, and those pay for everything. Long flat or losing
stretches are normal, which is why it is run across several pairs: a trend is usually happening somewhere.</p>
<p><b>Why costs matter less here.</b> A daily stop on EUR/USD is around 100 to 150 pips, so a 1.6-pip spread is
about 0.01R per trade, compared with roughly 0.2R on the 15m hybrid. Holding for weeks adds overnight swap
instead. Swaps here use one fixed table (Feb 2026 rates) for the whole history, so carry before 2022, when rates
were near zero, is not modelled accurately.</p>
<p><b>Daily vs 4H signals.</b> 4H signals react faster and trade more, but pick up more false breakouts. The
walk-forward chooses between them using past data only.</p>
"""


def verdict(port_wf: Dict[str, float], per_pair: Dict[str, Dict[str, float]]) -> str:
    pos = [p for p, r in per_pair.items() if r["Net P&L"] > 0]
    s = (f"Walk-forward portfolio (unseen data only): {port_wf['Return %']:+.1f}%, Sharpe {port_wf['Sharpe']:.2f}, "
         f"max drawdown {port_wf['Max DD %']:.1f}%, {port_wf['Trades']:.0f} trades. "
         f"{len(pos)} of {len(per_pair)} pairs made money out-of-sample.")
    total = sum(r["Net P&L"] for r in per_pair.values())
    top = max(per_pair, key=lambda k: per_pair[k]["Net P&L"]) if per_pair else None
    if top and total > 0 and per_pair[top]["Net P&L"] > 0.75 * total:
        s += (f" Most of the profit came from {top}, so the result leans on one market's trends "
              "rather than a broad edge.")
    if port_wf["Trades"] < 30:
        s += " Too few trades to judge: download more history."
    elif port_wf["Sharpe"] > 0.5 and port_wf["Net P&L"] > 0:
        s += " Worth paper-trading next to the hybrid."
    elif port_wf["Net P&L"] > 0:
        s += " Positive but weak: treat it as a maybe."
    else:
        s += " No edge on unseen data with these settings."
    return html.escape(s)


def write(runs: List[TFRun], a, path: Path, synthetic: bool) -> None:
    eq0 = a.equity
    rows = {v.label: stats(v, eq0) for tr in runs for v in tr.variants.values()}
    port_live = portfolio([t for tr in runs for t in tr.variants["live"].result.trades], eq0,
                          "Portfolio, daily signals (in-sample)", a.mc_runs)
    head = {port_live.label: stats(port_live, eq0)}
    per_pair_wf = {}
    if a.wfo_folds:
        port_wf = portfolio([t for tr in runs for t in tr.wfo.oos_trades], eq0,
                            "Portfolio, walk-forward OOS", a.mc_runs)
        head[port_wf.label] = stats(port_wf, eq0)
        for tr in runs:
            v = Variant(f"{tr.tf} walk-forward OOS", tr.tf,
                        BacktestResult(tr.wfo.oos_equity, tr.wfo.oos_trades, eq0), tr.wfo_mc)
            per_pair_wf[tr.tf] = rows[v.label] = stats(v, eq0)
    span = "; ".join(f"{tr.tf} {tr.bars[0].ts:%b %Y}-{tr.bars[-1].ts:%b %Y}, median spread "
                     f"{tr.median_spread_pips:.1f} pips" for tr in runs)
    parts = [f"<!doctype html><html lang=en><head><meta charset=utf-8>"
             f"<meta name=viewport content='width=device-width,initial-scale=1'>"
             f"<title>Forex trend following</title><style>{CSS}</style></head><body><main>",
             "<h1>Forex trend following (Donchian breakout)</h1>",
             f"<p class=mut>Generated {date.today():%d %b %Y}. {html.escape(span)}. ${eq0:,.0f} per pair account, "
             "0.5% risk per trade, OANDA bid/ask prices.</p>"]
    if synthetic:
        parts.append("<div class=card><b>Synthetic data.</b> Made-up prices: the numbers mean nothing.</div>")
    if a.wfo_folds:
        parts.append(f"<div class='card verdict'><b>Verdict</b><br>{verdict(head[port_wf.label], per_pair_wf)}</div>")
    parts.append("<h2>Portfolio</h2>" + _table(head))
    parts.append(f"<img alt='portfolio drawdown' src='{chart_drawdown([TFRun('all', [], {'live': port_live})], ('live',), eq0)}'>")
    if a.wfo_folds:
        parts.append(f"<img alt='portfolio walk-forward' src='{chart_drawdown([TFRun('all', [], {'live': port_wf})], ('live',), eq0)}'>")
        parts.append("<h2>Each pair on unseen data</h2>" + _table(per_pair_wf))
        parts.append(f"<img alt='walk-forward per pair' src='{chart_wfo(runs, eq0)}'>")
    parts.append("<h2>Each pair, whole period</h2>")
    parts.append(f"<img alt='equity per pair' src='{chart_equity(runs, ('live',), eq0, 'Daily signals, whole period (in-sample)')}'>")
    parts.append(_table({v.label: rows[v.label] for tr in runs for k, v in tr.variants.items() if k in ("live", "h4")}))
    parts.append("<h2>Costs</h2>")
    parts.append(f"<img alt='costs' src='{chart_costs({tr.variants['live'].label: rows[tr.variants['live'].label] for tr in runs})}'>")
    parts.append(_table({v.label: rows[v.label] for tr in runs for k, v in tr.variants.items() if k in ("nocost", "stress")}))
    parts.append("<h2>Monte Carlo per pair</h2>" + f"<img alt='monte carlo' src='{chart_mc(runs, eq0, a.mc_runs)}'>")
    if a.wfo_folds:
        parts.append("<h2>Walk-forward folds</h2>")
        for tr in runs:
            parts.append(f"<h3>{tr.tf}</h3>" + _wfo_table(tr))
    parts.append(f"<h2>How trend following works</h2>{THEORY}")
    parts.append("</main></body></html>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default=MAJORS)
    ap.add_argument("--granularity", default="H4")
    ap.add_argument("--data-dir", default=str(HERE / "data" / "oanda"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--equity", type=float, default=100_000.0)
    ap.add_argument("--wfo-folds", type=int, default=5)
    ap.add_argument("--mc-runs", type=int, default=1_000)
    ap.add_argument("--synthetic", type=int, default=0, metavar="DAYS")
    a = ap.parse_args(argv)
    runs = []
    for pair in [p.strip().upper() for p in a.pairs.split(",") if p.strip()]:
        print(pair, file=sys.stderr)
        runs.append(run_pair(pair, load_candles(pair, a.granularity, Path(a.data_dir), a.synthetic), a))
    out = Path(a.out) if a.out else HERE / "reports" / f"trend_{a.granularity}.html"
    write(runs, a, out, bool(a.synthetic))
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
