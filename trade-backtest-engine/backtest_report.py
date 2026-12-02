#!/usr/bin/env python
"""Backtest the forex hybrid strategy on one or more candle timeframes and
write an HTML report (charts + tables) you can open in a browser.

1. Download history once (read-only, safe while the bot runs):

       python fetch_forex_history.py --pairs EUR_USD --granularity M5,M15 --days 365

2. Build the report:

       python backtest_report.py --pair EUR_USD --timeframes M15,M5

   It prints the report's path, e.g. reports\\EUR_USD_M15_vs_M5.html.
   Double-click it (or ``start reports\\EUR_USD_M15_vs_M5.html``).

No data yet? ``--synthetic`` runs the same report on made-up prices to check
the plumbing (the numbers mean nothing).

What is compared, per timeframe:

* **live settings**: the hybrid exactly as the bot runs it.
* **time-matched** (timeframes other than M15): indicator lookbacks scaled so
  they cover the same clock time as on 15m (e.g. ATR 14 x 15m = ATR 42 x 5m),
  and ATR stops widened by sqrt(scale) so stops are about the same size in
  pips. Without this, "5m" silently means "3x shorter memory, ~1.7x tighter
  stops", which is a different strategy.
* **before costs**: the same trades with bid = ask = mid, to show cost drag.
* **spread x1.5**: costs 50% worse than recorded, a stress test.
* **walk-forward**: parameters (ADX threshold, quiet-ATR cut-off and, on
  faster timeframes, the lookback scale) are re-picked on all data up to a
  point (anchored) and only judged on the unseen stretch after it. Half of
  the history ends up out-of-sample.
* **Monte Carlo**: 1,000 reshuffles/bootstraps of the trade list.
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import math
import sys
import time as _time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from quant_lab.core.data import bars_from_dataframe  # noqa: E402
from quant_lab.core.engine import BacktestResult  # noqa: E402
from quant_lab.core.metrics import max_drawdown_pct, tear_sheet  # noqa: E402
from quant_lab.core.monte_carlo import MonteCarloReport, reshuffle  # noqa: E402
from quant_lab.core.wfo import WalkForwardReport, walk_forward  # noqa: E402
from quant_lab.forex.config import get_pair  # noqa: E402
from quant_lab.forex.data.oanda import GRANULARITY  # noqa: E402
from quant_lab.forex.engine import run_backtest  # noqa: E402
from quant_lab.forex.strategies import ForexHybrid  # noqa: E402

HERE = Path(__file__).resolve().parent
BASE_MINUTES = 15  # the timeframe the hybrid was designed and tuned on


class TimeScaledHybrid(ForexHybrid):
    """ForexHybrid with bar-count lookbacks multiplied by ``lookback_scale``
    (and ATR stops by its square root), so a faster timeframe can look back
    over the same clock time as the 15m design. ``lookback_scale=1`` is the
    plain hybrid."""

    name = "fx_hybrid"
    default_params = {**ForexHybrid.default_params, "lookback_scale": 1.0}

    def build_subs(self):
        s = float(self.params["lookback_scale"])
        if s != 1.0:
            p = self.params
            r = lambda n: max(2, int(round(n * s)))  # noqa: E731
            p["adx_period"], p["atr_period"] = r(p["adx_period"]), r(p["atr_period"])
            pb = {"bb_period": 20, "rsi_period": 14, "atr_period": 14, "atr_stop": 1.5, **p["pullback_params"]}
            pb.update(bb_period=r(pb["bb_period"]), rsi_period=r(pb["rsi_period"]),
                      atr_period=r(pb["atr_period"]), atr_stop=pb["atr_stop"] * math.sqrt(s))
            p["pullback_params"] = pb
            p["lookback_scale"] = 1.0  # applied; reset() must not apply it twice
        return super().build_subs()


@dataclass
class Variant:
    label: str
    tf: str
    result: BacktestResult
    mc: Optional[MonteCarloReport] = None
    note: str = ""


@dataclass
class TFRun:
    tf: str
    bars: list
    variants: Dict[str, Variant] = field(default_factory=dict)
    wfo: Optional[WalkForwardReport] = None
    wfo_mc: Optional[MonteCarloReport] = None
    median_spread_pips: float = float("nan")


# ---------------------------------------------------------------- data ----
def load_candles(pair: str, tf: str, data_dir: Path, synthetic_days: int = 0) -> pd.DataFrame:
    if synthetic_days:
        from quant_lab.forex.data import add_modeled_spread
        from quant_lab.forex.data.synthetic import synthetic_fx
        spec = get_pair(pair)
        return add_modeled_spread(synthetic_fx(spec, days=synthetic_days,
                                               bar_minutes=_minutes(tf)), spec)
    path = data_dir / f"{pair}_{tf}.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found. Run: python fetch_forex_history.py --pairs {pair} "
                         f"--granularity {tf}")
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def with_spread(df: pd.DataFrame, mult: float) -> pd.DataFrame:
    """Scale every bid/ask distance from mid by ``mult`` (0 = no spread)."""
    out = df.copy()
    for f in ("open", "high", "low", "close"):
        half = (out[f"ask_{f}"] - out[f"bid_{f}"]) / 2 * mult
        out[f"bid_{f}"], out[f"ask_{f}"] = out[f] - half, out[f] + half
    return out


def _minutes(tf: str) -> int:
    return int(pd.Timedelta(GRANULARITY[tf]).total_seconds() // 60)


def _bars(df: pd.DataFrame, pair: str) -> list:
    return list(bars_from_dataframe(df, symbol=pair, tz="UTC"))


# ------------------------------------------------------------- running ----
def run_timeframe(pair: str, tf: str, df: pd.DataFrame, a) -> TFRun:
    spec = get_pair(pair)
    scale = BASE_MINUTES / _minutes(tf)
    bars = _bars(df, pair)
    tr = TFRun(tf, bars, median_spread_pips=float(((df["ask_close"] - df["bid_close"]) / spec.pip_size).median()))

    def run(strat, b, eq):
        return run_backtest(strat, b, spec, eq)

    def add(key, label, strat, b, note=""):
        t0 = _time.time()
        res = run(strat, b, a.equity)
        mc = reshuffle([t.net_pnl for t in res.trades], a.equity, runs=a.mc_runs)
        tr.variants[key] = Variant(label, tf, res, mc, note)
        print(f"  {label}: {len(res.trades)} trades, net {tear_sheet(res)['Net PnL']:,.0f} "
              f"({_time.time() - t0:.0f}s)", file=sys.stderr)

    add("live", f"{tf} live settings", TimeScaledHybrid(pair=pair), bars,
        "The hybrid exactly as the bot runs it.")
    if abs(scale - 1) > 1e-9:
        add("matched", f"{tf} time-matched", TimeScaledHybrid(pair=pair, lookback_scale=scale), bars,
            f"Lookbacks x{scale:g} so they cover the same clock time as on 15m; ATR stops x{math.sqrt(scale):.2f}.")
    add("nocost", f"{tf} live settings, before costs", TimeScaledHybrid(pair=pair),
        _bars(with_spread(df, 0.0), pair), "Same rules with bid = ask = mid: what the signal earns before the spread.")
    add("stress", f"{tf} live settings, spread x1.5", TimeScaledHybrid(pair=pair),
        _bars(with_spread(df, 1.5), pair), "Spread 50% wider than recorded.")

    if a.wfo_folds:
        space = {"adx_trend": [20.0, 26.0], "atr_pct_low": [0.4, 0.6]}
        if abs(scale - 1) > 1e-9:
            space["lookback_scale"] = [1.0, scale]
        t0 = _time.time()
        tr.wfo = walk_forward(TimeScaledHybrid, space, bars, run, n_folds=a.wfo_folds,
                              train_fraction=0.5, anchored=True, initial_equity=a.equity, fixed_params={"pair": pair}, min_trades=5)
        tr.wfo_mc = reshuffle([t.net_pnl for t in tr.wfo.oos_trades], a.equity, runs=a.mc_runs)
        print(f"  {tf} walk-forward: {len(tr.wfo.oos_trades)} OOS trades ({_time.time() - t0:.0f}s)",
              file=sys.stderr)
    return tr


# --------------------------------------------------------------- stats ----
def stats(v: Variant, equity0: float) -> Dict[str, float]:
    r = v.result
    ts = tear_sheet(r)
    spread = sum(t.slippage for t in r.trades)
    fees = sum(t.fees for t in r.trades)
    carry = sum(t.carry for t in r.trades)
    pre = float(ts["Net PnL"]) + spread + fees - carry
    costs = spread + fees - carry
    risk = [t.initial_risk for t in r.trades if t.initial_risk > 0]
    days = max((r.equity.index[-1] - r.equity.index[0]).days, 1) if len(r.equity) else 1
    return {
        "Return %": ts["Return %"], "Sharpe": ts["Sharpe"], "Max DD %": ts["Max Drawdown %"],
        "Trades": ts["Trades"], "Trades / week": ts["Trades"] / days * 7,
        "Win rate %": ts["Win Rate %"], "Profit factor": ts["Profit Factor"], "Avg R": ts["Avg R"],
        "P&L before costs": pre, "Costs (spread+fees-swap)": costs, "Net P&L": ts["Net PnL"],
        "Cost per trade (R)": (costs / len(risk)) / np.mean(risk) if risk else np.nan,
        "Cost drag % of pre-cost": costs / pre * 100 if pre > 0 else np.nan,
        "MC p95 DD %": v.mc.drawdown_p95 if v.mc else np.nan,
        "MC P(loss)": v.mc.prob_loss * 100 if v.mc else np.nan,
    }


# -------------------------------------------------------------- charts ----
def _png(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _pct(eq: pd.Series, start: float) -> pd.Series:
    return (eq / start - 1) * 100


def chart_equity(runs: List[TFRun], keys, equity0, title) -> str:
    fig, ax = plt.subplots(figsize=(10, 4))
    for tr in runs:
        for k in keys:
            if k in tr.variants:
                v = tr.variants[k]
                ax.plot(v.result.equity.index, _pct(v.result.equity, equity0), label=v.label, lw=1.2)
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_ylabel("Return %"), ax.set_title(title), ax.legend(fontsize=8), ax.grid(alpha=0.3)
    return _png(fig)


def chart_drawdown(runs: List[TFRun], keys, equity0) -> str:
    fig, ax = plt.subplots(figsize=(10, 3))
    for tr in runs:
        for k in keys:
            if k in tr.variants:
                eq = tr.variants[k].result.equity
                dd = (eq / eq.cummax().clip(lower=equity0) - 1) * 100
                ax.fill_between(dd.index, dd, 0, alpha=0.35, label=tr.variants[k].label)
    ax.set_ylabel("Drawdown %"), ax.set_title("Drawdown from peak"), ax.legend(fontsize=8), ax.grid(alpha=0.3)
    return _png(fig)


def chart_costs(rows: Dict[str, Dict[str, float]]) -> str:
    labels = list(rows)
    pre = [rows[k]["P&L before costs"] for k in labels]
    cost = [-rows[k]["Costs (spread+fees-swap)"] for k in labels]
    net = [rows[k]["Net P&L"] for k in labels]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.bar(x - 0.27, pre, 0.27, label="before costs")
    ax.bar(x, cost, 0.27, label="costs")
    ax.bar(x + 0.27, net, 0.27, label="net")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_xticks(x, labels, rotation=12, fontsize=8)
    ax.set_ylabel("$"), ax.set_title("Where the money goes"), ax.legend(fontsize=8), ax.grid(alpha=0.3, axis="y")
    return _png(fig)


def chart_wfo(runs: List[TFRun], equity0) -> Optional[str]:
    if not any(tr.wfo and len(tr.wfo.oos_equity) for tr in runs):
        return None
    fig, ax = plt.subplots(figsize=(10, 3.6))
    for tr in runs:
        if tr.wfo and len(tr.wfo.oos_equity):
            ax.plot(tr.wfo.oos_equity.index, _pct(tr.wfo.oos_equity, equity0), label=f"{tr.tf} walk-forward (unseen data only)")
            for f in tr.wfo.folds:
                ax.axvline(f.test_start, color="grey", lw=0.4, ls=":")
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_ylabel("Return %"), ax.set_title("Walk-forward out-of-sample equity"), ax.legend(fontsize=8), ax.grid(alpha=0.3)
    return _png(fig)


def chart_mc(runs: List[TFRun], equity0, mc_runs) -> str:
    fig, ax = plt.subplots(figsize=(10, 3.2))
    for tr in runs:
        v = tr.variants["live"]
        pnl = np.array([t.net_pnl for t in v.result.trades])
        if pnl.size:
            rng = np.random.default_rng(42)
            finals = equity0 + rng.choice(pnl, size=(mc_runs, pnl.size)).sum(axis=1)
            ax.hist((finals / equity0 - 1) * 100, bins=40, alpha=0.5, label=v.label)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Final return % across 1,000 resampled trade sequences")
    ax.set_title("Monte Carlo: how lucky was the backtest?"), ax.legend(fontsize=8), ax.grid(alpha=0.3)
    return _png(fig)


# -------------------------------------------------------------- report ----
FMT = {"Trades": "{:,.0f}", "P&L before costs": "${:,.0f}", "Costs (spread+fees-swap)": "${:,.0f}",
       "Net P&L": "${:,.0f}", "Cost per trade (R)": "{:.2f}R"}


def _table(rows: Dict[str, Dict[str, float]]) -> str:
    cols = list(rows)
    metrics = list(next(iter(rows.values())))
    h = "<table><thead><tr><th></th>" + "".join(f"<th>{html.escape(c)}</th>" for c in cols) + "</tr></thead><tbody>"
    for m in metrics:
        cells = []
        for c in cols:
            v = rows[c][m]
            cells.append("n/a" if v is None or (isinstance(v, float) and not np.isfinite(v))
                         else FMT.get(m, "{:,.2f}").format(v))
        h += f"<tr><th>{html.escape(m)}</th>" + "".join(f"<td>{x}</td>" for x in cells) + "</tr>"
    return h + "</tbody></table>"


def _wfo_table(tr: TFRun) -> str:
    df = tr.wfo.folds_frame()
    keep = [c for c in df.columns if c.startswith("param_") or c in
            ("test_start", "test_end", "OOS Net PnL", "OOS Sharpe", "OOS Max DD %", "OOS Trades", "Note")]
    df = df[keep].copy()
    for c in ("test_start", "test_end"):
        df[c] = pd.to_datetime(df[c]).dt.strftime("%Y-%m-%d")
    df.columns = [c.replace("param_", "") for c in df.columns]
    return df.to_html(index=False, float_format=lambda x: f"{x:,.2f}", border=0)


CSS = """
:root{--bg:#fbfaf7;--fg:#1d1d1b;--mut:#6b6b66;--line:#e4e1d9;--card:#fff;--acc:#2f6f5e}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--mut:#a3a29b;--line:#34332f;--card:#1f1f1d;--acc:#7cc4ad}
 img{filter:invert(.92) hue-rotate(180deg)}}
body{background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,Segoe UI,sans-serif;margin:0}
main{max-width:1060px;margin:0 auto;padding:24px 16px 64px}
h1{font-size:26px;margin:.2em 0}h2{font-size:19px;margin-top:2em;border-bottom:1px solid var(--line);padding-bottom:4px}
.mut{color:var(--mut)}.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 18px;margin:14px 0}
table{border-collapse:collapse;font-size:13px;width:100%;display:block;overflow-x:auto}
th,td{padding:5px 9px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
thead th{color:var(--mut);font-weight:600}tbody th{text-align:left;font-weight:500}
img{max-width:100%;height:auto;border-radius:6px;margin:8px 0}
.verdict{border-left:4px solid var(--acc)}
"""


def write_report(pair: str, runs: List[TFRun], a, path: Path, synthetic: bool) -> None:
    eq0 = a.equity
    rows = {v.label: stats(v, eq0) for tr in runs for v in tr.variants.values()}
    main_rows = {v.label: rows[v.label] for tr in runs for k, v in tr.variants.items() if k in ("live", "matched")}
    for tr in runs:
        if tr.wfo:
            v = Variant(f"{tr.tf} walk-forward OOS", tr.tf,
                        BacktestResult(tr.wfo.oos_equity, tr.wfo.oos_trades, eq0), tr.wfo_mc)
            main_rows[v.label] = rows[v.label] = stats(v, eq0)

    span = ", ".join(f"{tr.tf}: {tr.bars[0].ts:%d %b %Y} to {tr.bars[-1].ts:%d %b %Y}, {len(tr.bars):,} candles, "
                     f"median spread {tr.median_spread_pips:.2f} pips" for tr in runs)
    verdict = auto_verdict(runs, rows)
    parts = [f"<!doctype html><html lang=en><head><meta charset=utf-8>"
             f"<meta name=viewport content='width=device-width,initial-scale=1'>"
             f"<title>{pair} timeframe backtest</title><style>{CSS}</style></head><body><main>",
             f"<h1>{pair} hybrid: {' vs '.join(tr.tf for tr in runs)}</h1>",
             f"<p class=mut>Generated {date.today():%d %b %Y}. {html.escape(span)}. "
             f"Starting equity ${eq0:,.0f}, risk per trade from ForexRiskLimits, OANDA bid/ask prices "
             f"(every fill pays the real spread).</p>"]
    if synthetic:
        parts.append("<div class=card><b>Synthetic data.</b> This run used made-up prices to test the plumbing. "
                     "The numbers say nothing about real edge.</div>")
    parts.append(f"<div class='card verdict'><b>Verdict</b><br>{verdict}</div>")
    parts.append("<h2>Headline numbers</h2>" + _table(main_rows))
    parts.append(f"<img alt='equity curves' src='{chart_equity(runs, ('live', 'matched'), eq0, 'Equity, whole period (in-sample)')}'>")
    parts.append(f"<img alt='drawdowns' src='{chart_drawdown(runs, ('live',), eq0)}'>")
    parts.append("<h2>Costs: what the spread takes</h2><p>“Before costs” replays the same rules with no spread. "
                 "The gap to “net” is what you pay the broker. “Cost per trade (R)” is the average cost "
                 "as a fraction of the amount risked on the trade: 0.10R means every trade starts 10% of "
                 "its stop in the red.</p>")
    cost_rows = {v.label: rows[v.label] for tr in runs for k, v in tr.variants.items() if k in ("live", "matched")}
    parts.append(f"<img alt='cost breakdown' src='{chart_costs(cost_rows)}'>")
    parts.append(_table({v.label: rows[v.label] for tr in runs for v in tr.variants.values()}))
    wimg = chart_wfo(runs, eq0)
    if wimg:
        parts.append("<h2>Walk-forward (the honest test)</h2><p>Each window picks its parameters on the "
                     "past only, then trades the next stretch it has never seen. Only those unseen stretches "
                     "are stitched together below. If this line looks much worse than the whole-period curve, "
                     "the whole-period result was flattered by hindsight.</p>")
        parts.append(f"<img alt='walk-forward' src='{wimg}'>")
        for tr in runs:
            if tr.wfo:
                parts.append(f"<h3>{tr.tf} folds</h3>" + _wfo_table(tr))
    parts.append("<h2>Monte Carlo</h2><p>The same trades, drawn in random order 1,000 times. Wide spread = "
                 "the result leans on a few lucky trades. Bars left of zero are runs that lost money.</p>")
    parts.append(f"<img alt='monte carlo' src='{chart_mc(runs, eq0, a.mc_runs)}'>")
    parts.append(f"<h2>Why timeframe changes noise and costs</h2>{THEORY}")
    parts.append("<h2>Re-run it</h2><pre>python fetch_forex_history.py --pairs EUR_USD --granularity M5,M15 --days 365\n"
                 "python backtest_report.py --pair EUR_USD --timeframes M15,M5</pre></main></body></html>")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(parts), encoding="utf-8")


THEORY = """
<p><b>Noise grows slower than time.</b> If price moves were random, the typical move over a window grows with
the <i>square root</i> of its length. A 15m candle covers 3 times the clock time of a 5m candle, but its
typical range is only about &radic;3 &asymp; 1.7 times bigger. So a 5m candle is mostly wiggle: the
signal-to-noise ratio of each bar is lower, and indicators built on a few 5m bars react to that wiggle.</p>
<p><b>The spread does not shrink.</b> You pay roughly the same spread (about 1 to 1.6 pips on EUR/USD) on
every trade whatever the candle size. Stops and targets on 5m are sized from 5m volatility, so they are about
1.7 times smaller in pips. The same spread is then about 1.7 times bigger as a share of what you risk, and
with more trades you pay it more often. A strategy needs a bigger edge per trade on 5m just to break even.</p>
<p><b>Worked example.</b> A 15m trade with a 15-pip stop pays 1.5 pips of spread: 0.10R. The same idea on 5m
with a stop of 15/&radic;3 &asymp; 9 pips pays the same 1.5 pips: 0.17R. If the strategy's raw edge is
0.15R per trade, it makes money on 15m and loses on 5m.</p>
<p><b>Same name, different strategy.</b> "ADX 14" means 3.5 hours of history on 15m but 70 minutes on 5m.
That is why this report also runs a <i>time-matched</i> 5m version (lookbacks &times;3, stops &times;&radic;3)
and lets walk-forward choose between the two on past data only.</p>
<p><b>Why checking more often does not help the 15m bot.</b> Its rules only look at closed 15m candles, so
nothing it decides can change between closes.</p>
"""


def auto_verdict(runs: List[TFRun], rows) -> str:
    """A plain sentence or two from the numbers; the person reading still decides."""
    def wf(tr):
        return rows.get(f"{tr.tf} walk-forward OOS")
    base = next((tr for tr in runs if _minutes(tr.tf) == BASE_MINUTES), runs[0])
    lines = []
    for tr in runs:
        r = wf(tr) or rows[tr.variants["live"].label]
        lines.append(f"{tr.tf}{' walk-forward' if wf(tr) else ''}: {r['Return %']:+.1f}% "
                     f"(Sharpe {r['Sharpe']:.2f}, max DD {r['Max DD %']:.1f}%, {r['Trades']:.0f} trades, "
                     f"costs {r['Cost per trade (R)']:.2f}R per trade).")
    others = [tr for tr in runs if tr is not base]
    few = [tr.tf for tr in runs if (wf(tr) or rows[tr.variants["live"].label])["Trades"] < 30]
    if few:
        lines.append(f"Too few trades to judge ({', '.join(few)} under 30). Download more history "
                     "(--days) before drawing conclusions.")
    elif others and wf(base) and all(wf(o) for o in others):
        b = wf(base)
        better = [o.tf for o in others if wf(o)["Sharpe"] > b["Sharpe"] and wf(o)["Net P&L"] > b["Net P&L"]]
        if all(wf(tr)["Net P&L"] <= 0 for tr in runs):
            lines.append("No timeframe made money on unseen data. A faster timeframe won't fix a strategy "
                         "that has no edge before costs.")
        elif better:
            lines.append(f"On unseen data {', '.join(better)} beat {base.tf}. Paper-trade it next to {base.tf} "
                         "before trusting it.")
        else:
            lines.append(f"On unseen data no faster timeframe beat {base.tf}. Stay on {base.tf}.")
    return "<br>".join(html.escape(x) for x in lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", default="EUR_USD")
    ap.add_argument("--timeframes", default="M15,M5")
    ap.add_argument("--data-dir", default=str(HERE / "data" / "oanda"))
    ap.add_argument("--out", default=None, help="HTML path (default reports/<PAIR>_<TFs>.html)")
    ap.add_argument("--equity", type=float, default=100_000.0)
    ap.add_argument("--wfo-folds", type=int, default=4, help="0 skips walk-forward (faster)")
    ap.add_argument("--mc-runs", type=int, default=1_000)
    ap.add_argument("--synthetic", type=int, default=0, metavar="DAYS",
                    help="use DAYS of made-up prices instead of downloaded data")
    a = ap.parse_args(argv)
    pair = a.pair.upper()
    tfs = [t.strip().upper() for t in a.timeframes.split(",") if t.strip()]
    runs = []
    for tf in tfs:
        print(f"{pair} {tf}", file=sys.stderr)
        df = load_candles(pair, tf, Path(a.data_dir), a.synthetic)
        runs.append(run_timeframe(pair, tf, df, a))
    out = Path(a.out) if a.out else HERE / "reports" / f"{pair}_{'_vs_'.join(tfs)}.html"
    write_report(pair, runs, a, out, bool(a.synthetic))
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
