#!/usr/bin/env python
"""Does a trend filter improve on simply holding gold?

    python gold_filter_lab.py [--data-dir data/oanda]

Needs data/oanda/XAU_USD_H4.csv (fetch_forex_history.py --pair XAU_USD
--granularity H4). Writes reports/gold_trend_filter.html.

A grid of long-only filters (hold gold above its moving average, or while
its N-day return is positive; with or without volatility targeting) is run
over the whole history and checked the same way as strategy_lab.py:
anchored walk-forward, deflated Sharpe, PBO and the all-settings blend.
The walk-forward result is then compared with buy-and-hold on the same
unseen days, including a block bootstrap of the Sharpe difference.
See quant_lab/forex/gold_filter.py for the cost and financing model.
"""

from __future__ import annotations

import argparse
import html
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from backtest_report import CSS, _png, load_candles  # noqa: E402
from quant_lab.forex.gold_filter import (GOLD, buy_and_hold, sharpe_diff_bootstrap,  # noqa: E402
                                         time_in_market, trend_filter)
from quant_lab.forex.momentum import TRADING_DAYS, daily_panel  # noqa: E402
from strategy_lab import Family, analyse, ann_sharpe, grade, max_dd, scaled, vector_family  # noqa: E402

HERE = Path(__file__).resolve().parent
GRID = {"rule": ["sma", "mom"], "n": [50, 100, 200, 250], "target_vol": [None, 0.15]}


def stats(r: pd.Series, in_market: float = float("nan"), cost: float = float("nan")) -> dict:
    yrs = len(r) / TRADING_DAYS
    return {"sharpe": ann_sharpe(r), "ret": float(r.sum() / yrs * 100),
            "vol": float(r.std(ddof=1) * TRADING_DAYS ** 0.5 * 100), "dd": max_dd(r),
            "dd10": max_dd(scaled(r)), "in": in_market * 100, "cost": cost}


def _row(name: str, s: dict, bold: bool = False) -> str:
    f = (lambda v, fmt: "–" if v != v else format(v, fmt))  # noqa: E731  (NaN -> dash)
    name = f"<b>{html.escape(name)}</b>" if bold else html.escape(name)
    return (f"<tr><th>{name}</th><td>{f(s['sharpe'], '.2f')}</td><td>{f(s['ret'], '+.1f')}%</td>"
            f"<td>{f(s['vol'], '.1f')}%</td><td>{f(s['dd'], '.1f')}%</td><td>{f(s['dd10'], '.1f')}%</td>"
            f"<td>{f(s['in'], '.0f')}%</td><td>{f(s['cost'], '.2f')}%</td></tr>")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(HERE / "data" / "oanda"))
    ap.add_argument("--out", default=str(HERE / "reports" / "gold_trend_filter.html"))
    a = ap.parse_args(argv)
    panel = daily_panel({GOLD: load_candles(GOLD, "H4", Path(a.data_dir))})

    fam = vector_family("Gold trend filter (long-only)", "", trend_filter, GRID, panel)
    analyse(fam)
    r = fam.result
    wf = r["wfo"]
    days = wf.index

    bh_net, bh_cost, _ = buy_and_hold(panel)
    bhv_net, bhv_cost, _ = buy_and_hold(panel, target_vol=0.15)
    blend = pd.DataFrame(fam.trials).mean(axis=1)
    years = len(days) / TRADING_DAYS
    full = pd.DataFrame(fam.trials).index

    def cost_yr(c, idx):
        return float(c.reindex(idx).sum() / (len(idx) / TRADING_DAYS) * 100)

    p_bh = sharpe_diff_bootstrap(wf, bh_net.reindex(days))
    p_bhv = sharpe_diff_bootstrap(wf, bhv_net.reindex(days))
    p_blend = sharpe_diff_bootstrap(blend.reindex(days), bh_net.reindex(days))

    oos_rows = (_row("Walk-forward trend filter", stats(wf), True)
                + _row("All-settings blend of filters", stats(blend.reindex(days)))
                + _row("Buy and hold gold", stats(bh_net.reindex(days), 1.0, cost_yr(bh_cost, days)), True)
                + _row("Buy and hold, sized to 15% vol", stats(bhv_net.reindex(days), 1.0, cost_yr(bhv_cost, days))))
    trial_rows = ""
    for lab, ser in fam.trials.items():
        p = dict(kv.split("=") for kv in lab.split(", "))
        trial_rows += _row(lab, stats(ser, time_in_market(panel, p["rule"], int(p["n"])), fam.cost_per_year[lab]))
    trial_rows += _row("Buy and hold gold (same period)", stats(bh_net.reindex(full), 1.0, cost_yr(bh_cost, full)), True)
    trial_rows += _row("Buy and hold, sized to 15% vol", stats(bhv_net.reindex(full), 1.0, cost_yr(bhv_cost, full)), True)
    head = ("<thead><tr><th></th><th>Sharpe</th><th>Return / yr</th><th>Volatility</th><th>Max drawdown</th>"
            "<th>Max DD at 10% vol</th><th>Time in gold</th><th>Costs / yr</th></tr></thead>")

    yr = pd.DataFrame({"Filter (walk-forward)": wf, "Buy and hold": bh_net.reindex(days)})
    yearly = yr.groupby(yr.index.year).sum() * 100
    yearly_rows = "".join(f"<tr><th>{y}</th><td>{v.iloc[0]:+.1f}%</td><td>{v.iloc[1]:+.1f}%</td>"
                          f"<td>{v.iloc[0] - v.iloc[1]:+.1f}%</td></tr>" for y, v in yearly.iterrows())
    picks = "".join(f"<tr><td>{s:%Y-%m-%d}</td><td>{e:%Y-%m-%d}</td><td style='text-align:left'>{html.escape(p)}</td></tr>"
                    for s, e, p in r["picks"])

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    for lab, ser in [("Trend filter (walk-forward)", wf), ("Buy and hold gold", bh_net.reindex(days)),
                     ("Blend of all filters", blend.reindex(days))]:
        eq = (1 + ser).cumprod()
        ax1.plot(eq.index, (eq - 1) * 100, label=lab, lw=1.3)
        ax2.plot(eq.index, -(1 - eq / eq.cummax()) * 100, lw=1.0)
    ax1.set_ylabel("Cumulative excess return %"), ax1.legend(fontsize=8), ax1.grid(alpha=0.3)
    ax1.set_title("Unseen (walk-forward) years only")
    ax2.set_ylabel("Drawdown %"), ax2.grid(alpha=0.3)
    chart = _png(fig)

    s_wf, s_bh, s_bhv = stats(wf), stats(bh_net.reindex(days)), stats(bhv_net.reindex(days))
    better_sr = s_wf["sharpe"] > s_bh["sharpe"]
    verdict = (f"On the {years:.1f} unseen years, the walk-forward trend filter had a Sharpe of <b>{s_wf['sharpe']:.2f}</b> "
               f"against <b>{s_bh['sharpe']:.2f}</b> for buy-and-hold, with a maximum drawdown of {s_wf['dd']:.1f}% "
               f"against {s_bh['dd']:.1f}%. ")
    verdict += (f"In {p_bh * 100:.0f}% of bootstrap resamples the filter had the higher Sharpe "
                f"(50% means no evidence either way; you'd want 90% or more). ")
    if better_sr and p_bh >= 0.9:
        verdict += "That is reasonable evidence the filter improves on holding gold."
    elif better_sr:
        verdict += "The filter came out ahead, but not by enough to rule out luck."
    else:
        verdict += "The filter didn't improve on simply holding gold."
    verdict += (f" <br><br>The fairer comparison is with buy-and-hold resized to 15% volatility, because most of the "
                f"filter settings use the same sizing: that scored <b>{s_bhv['sharpe']:.2f}</b> on the same days "
                f"(drawdown {s_bhv['dd']:.1f}%), and the filter beat it in {p_bhv * 100:.0f}% of resamples. ")
    verdict += ("So the trend filter isn't what helps; sizing to volatility is." if s_bhv["sharpe"] >= s_wf["sharpe"]
                else "The filter adds something on top of volatility sizing.")

    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content='width=device-width,initial-scale=1'><title>Gold trend filter</title>
<style>{CSS}</style></head><body><main>
<h1>Gold: trend filter vs buy and hold</h1>
<p class=mut>Generated {date.today():%d %b %Y}. OANDA XAU/USD bid/ask, daily closes at 00:00 UTC,
{r['years']:.1f} years after a warm-up year. Excess returns: both sides pay the USD rate plus 1%/yr financing
on what they hold, as a gold CFD does.</p>
<div class='card verdict'>{verdict}</div>
<h2>Unseen years: filter vs holding</h2>
<table>{head}<tbody>{oos_rows}</tbody></table>
<p class=mut>Bootstrap (21-day blocks): filter beats buy-and-hold {p_bh:.0%}, beats vol-sized buy-and-hold
{p_bhv:.0%}; blend beats buy-and-hold {p_blend:.0%}.</p>
<img alt='equity and drawdown' src='{chart}'>
<h2>Overfitting checks on the filter grid</h2>
<table><thead><tr><th>Grade</th><th>Walk-forward Sharpe</th><th>Naive best</th><th>Median setting</th>
<th>Blend</th><th>Deflated Sharpe</th><th>PBO</th><th>Settings</th></tr></thead><tbody><tr>
<td><b>{grade(r)}</b></td><td>{r['wfo_sharpe']:.2f}</td><td>{r['naive_sharpe']:.2f}</td>
<td>{r['median_trial_sharpe']:.2f}</td><td>{r['blend_sharpe']:.2f}</td><td>{r['dsr']:.2f}</td><td>{r['pbo']:.2f}</td>
<td>{r['trials']}</td></tr></tbody></table>
<p class=mut>Same definitions as the strategy comparison report. Note the grade compares with zero, not with
buy-and-hold: a filter can be "Credible" and still lose to just holding gold.</p>
<h2>Year by year (unseen years)</h2>
<table><thead><tr><th>Year</th><th>Filter</th><th>Buy and hold</th><th>Difference</th></tr></thead>
<tbody>{yearly_rows}</tbody></table>
<p class=mut>Simple sums of daily excess returns. A trend filter should lose a little in strong up years
(it's late back in) and win in long falls. If it only ever loses, it's paying for insurance that never pays out.</p>
<h2>Setting picked for each test window</h2>
<table><thead><tr><th>test from</th><th>to</th><th style='text-align:left'>setting</th></tr></thead>{picks}</table>
<h2>Every setting, full period (in-sample)</h2>
<table>{head}<tbody>{trial_rows}</tbody></table>
<h2>Why a trend filter on something you'd hold anyway</h2>
<p>Gold has risen over the decade, so the bar isn't "make money", it's "beat holding it". A filter steps out
when gold is below its average or down over the lookback. It misses the first part of every rally and sits through
whipsaws, so it usually earns less than holding. It earns its keep only if the falls it avoids are big enough,
which shows up as a higher Sharpe or a much smaller drawdown at the same volatility.</p>
<p>The rules: <b>sma</b> holds gold above its N-day average; <b>mom</b> holds it while its N-day return is
positive. <b>target_vol=0.15</b> resizes the position to 15% annual volatility (up to 2x), else 1x notional.</p>
</main></body></html>"""
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    print(f"WF Sharpe {s_wf['sharpe']:.2f} (DD {s_wf['dd']:.1f}%) vs buy&hold {s_bh['sharpe']:.2f} "
          f"(DD {s_bh['dd']:.1f}%); P(filter>B&H) {p_bh:.2f}; blend {r['blend_sharpe']:.2f}, "
          f"DSR {r['dsr']:.2f}, PBO {r['pbo']:.2f}, grade {grade(r)}", file=sys.stderr)
    print(yearly.round(1).to_string(), file=sys.stderr)
    print(f"report: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
