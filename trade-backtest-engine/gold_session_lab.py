#!/usr/bin/env python
"""Gold session breakout: is there an edge, and does it fit a $2.5k prop account?

    python fetch_forex_history.py --pairs XAU_USD --granularity H1 --days 3650
    python gold_session_lab.py                 # writes reports/gold_session.html

Rules: quant_lab/forex/strategies/gold_session.py (an hourly candle closes
outside the Asian or London-morning range; stop 1-1.5 x hourly ATR; target
1.5R or 3R; flat by 16:00 New York; no entries on the 10:00 and 14:00 New
York candles, when US news comes out).

Same bar as every other test (docs/strategy-scoreboard.md):

1. **Discovery set**: XAU_USD hourly bid/ask candles, 16 settings (window x
   stop x target x EMA filter). Anchored walk-forward, deflated Sharpe, PBO,
   median setting, all-settings blend.
2. **Baselines** for the setting walk-forward picks last: 30 coin-flip
   directions on the same days, every trade reversed, and always long on
   every breakout. Gold tripled in these ten years, so a long-biased rule has
   to beat "just buy" to show the range adds anything.
3. **Untouched instruments**: the same 16 settings on the 7 FX majors (H1),
   which the rule was not designed on.
4. **Prop fit**: the frozen setting copied onto a $2,500 Alpha Direct account
   at about $17.50 risk a trade. Share of the last year's trades whose stop
   was too wide for 0.01 lot (1 oz) inside the $25 per-asset limit, trades a
   week, worst day, and how often a fresh account hits the 5% trailing or 3%
   daily limit within a year.

Every trade is closed by 16:00 New York, so no overnight financing is paid.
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

from backtest_report import CSS, _bars, _png, load_candles  # noqa: E402
from ifvg_lab import Universe, _f, as_family, run_universe  # noqa: E402
from quant_lab.core.wfo import param_grid  # noqa: E402
from quant_lab.forex.config import get_pair  # noqa: E402
from quant_lab.forex.engine import run_backtest  # noqa: E402
from quant_lab.forex.strategies.gold_session import GoldSessionBreakout  # noqa: E402
from quant_lab.research.lab_progress import LabProgress  # noqa: E402
from strategy_lab import EQ0, MAJORS, RATES, _label, ann_sharpe, grade  # noqa: E402
from universe_lab import prop_check  # noqa: E402

HERE = Path(__file__).resolve().parent
GOLD = "XAU_USD"
GRID = {"window": ["london", "ny"], "atr_stop": [1.0, 1.5], "rr": [1.5, 3.0], "ema": [0, 100]}
DISCOVERY = ("Discovery: gold, H1", [GOLD], "H1")
HOLDOUTS = [("7 FX majors, H1 (untouched)", MAJORS, "H1")]
N_SEEDS = 30

# Alpha Direct $2,500 (see core/live/prop.py and docs/theory/prop-account-alerts.md)
PROP_BALANCE = 2_500.0
PROP_RISK = 17.5             # $ aimed at per trade
PROP_ASSET_LIMIT = 25.0      # $ max open loss on one instrument
RISK_BUFFER = 1.1            # prop.py adds 10% for spread and slippage
OZ_PER_MIN_LOT = 1.0         # 0.01 lot of a 100 oz contract


def settings() -> list:
    return [(_label(p), p) for p in param_grid(GRID)]


def yearly(r: pd.Series) -> pd.Series:
    return r.groupby(r.index.year).sum() * 100


def prop_fit(params: dict, data_dir: Path) -> dict:
    """Copy every trade of ``params`` onto the prop account at $17.50 risk
    (its R multiple x $17.50), skipping the ones whose stop was too wide for
    the minimum lot. Stop width in $ is judged at the price of the day."""
    bars = _bars(load_candles(GOLD, "H1", data_dir), GOLD)
    res = run_backtest(GoldSessionBreakout(**params), bars, get_pair(GOLD), EQ0, rates=RATES)
    rows = []
    for t in res.trades:
        if not t.initial_risk or not t.qty:
            continue
        stop_usd = t.initial_risk / abs(t.qty)          # $ per ounce from entry to stop
        rows.append({"exit": pd.Timestamp(t.exit_ts), "entry": pd.Timestamp(t.entry_ts),
                     "r": t.net_pnl / t.initial_risk, "stop_usd": stop_usd,
                     "fits": stop_usd * OZ_PER_MIN_LOT * RISK_BUFFER <= PROP_ASSET_LIMIT,
                     "same_hour": t.exit_ts == t.entry_ts})
    df = pd.DataFrame(rows).set_index("exit").sort_index()
    last = df[df.index >= df.index[-1] - pd.Timedelta(days=365)]
    pnl = (df["r"] * PROP_RISK / PROP_BALANCE)
    pnl.index = df.index
    pnl = pnl.groupby(level=0).sum()
    chk = prop_check(pnl, target=10.0)                 # Alpha Direct has no target: count breaches only
    copied = last[last["fits"]]
    weeks = 52.0
    ny = df["entry"].dt.tz_convert("America/New_York")
    held_weekend = int(((df.index.tz_convert("America/New_York").date != ny.dt.date)).sum())
    return {
        "trades_last_year": len(last), "fit_share": float(last["fits"].mean()) if len(last) else float("nan"),
        "stop_median_last": float(last["stop_usd"].median()), "stop_p90_last": float(last["stop_usd"].quantile(0.9)),
        "per_week": len(copied) / weeks, "r_last": float(copied["r"].mean()) if len(copied) else float("nan"),
        "usd_last": float(copied["r"].sum() * PROP_RISK), "same_hour": float(df["same_hour"].mean()),
        "overnight": held_weekend, **chk,
    }


def write(path: Path, disc: Universe, fam, frozen: str, base: dict, holds: List[Universe], labels: List[str],
          fit: dict) -> None:
    r = fam.result
    st = {lab: disc.stats(lab) for lab in labels}
    mids = np.array([st[l]["r_mid"] for l in labels])
    nets = np.array([st[l]["r_net"] for l in labels])
    g = grade(r)
    real = disc.stats(frozen)
    coin = np.array([s["sharpe"] for s in base["coin"]])
    pct = float((coin < real["sharpe"]).mean() * 100)
    long_s, fade_s = base["long"], base["fade"]

    def srow(name, s) -> str:
        return (f"<tr><th>{name}</th><td>{s['trades_yr']:.0f}</td><td>{_f(s['r_mid'], sign=True)}</td>"
                f"<td>{_f(s['r_net'], sign=True)}</td><td>{_f(s['sharpe'])}</td><td>{s['ret_yr']:+.1f}%</td>"
                f"<td>{s['dd']:.0f}%</td></tr>")

    base_rows = "".join(srow(n, s) for n, s in [("Gold session breakout (frozen)", real),
                                                ("Always long on every breakout", long_s),
                                                ("Every trade reversed", fade_s)])
    base_rows += (f"<tr><th>Coin-flip direction ({len(coin)} seeds, mean)</th><td>{real['trades_yr']:.0f}</td>"
                  f"<td>{_f(np.mean([s['r_mid'] for s in base['coin']]), sign=True)}</td>"
                  f"<td>{_f(np.mean([s['r_net'] for s in base['coin']]), sign=True)}</td>"
                  f"<td>{_f(float(coin.mean()))}</td><td>{np.mean([s['ret_yr'] for s in base['coin']]):+.1f}%</td>"
                  f"<td></td></tr>")
    hold_rows = ""
    for u in holds:
        if not u.runs:
            hold_rows += f"<tr><th>{html.escape(u.name)}</th><td colspan=8 class=mut>skipped: no data</td></tr>"
            continue
        s = u.stats(frozen)
        blend = ann_sharpe(pd.DataFrame({l: u.portfolio(l) for l in labels}).fillna(0).mean(axis=1))
        pos = np.mean([u.stats(l)["sharpe"] > 0 for l in labels]) * 100
        hold_rows += srow(html.escape(u.name), s).replace("</tr>", f"<td>{_f(blend)}</td><td>{pos:.0f}%</td></tr>")

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    ax.scatter(mids, nets, s=18, color="#2f6f5e")
    ax.axhline(0, color="grey", lw=0.6), ax.axvline(0, color="grey", lw=0.6)
    ax.set_xlabel("avg R per trade at mid (no costs)"), ax.set_ylabel("avg R per trade after costs")
    ax.set_title(f"{len(labels)} settings, gold H1"), ax.grid(alpha=0.3)
    ax = axes[1]
    ax.hist(coin, bins=15, color="#b9b5aa")
    ax.axvline(real["sharpe"], color="#2f6f5e", lw=2, label=f"frozen ({real['sharpe']:.2f})")
    ax.axvline(long_s["sharpe"], color="#3a6fb0", lw=2, ls=":", label=f"always long ({long_s['sharpe']:.2f})")
    ax.axvline(fade_s["sharpe"], color="#b04a3a", lw=2, ls="--", label=f"reversed ({fade_s['sharpe']:.2f})")
    ax.set_xlabel("Sharpe"), ax.set_title(f"Baselines, {len(coin)} coin flips")
    ax.legend(fontsize=8), ax.grid(alpha=0.3)
    chart1 = _png(fig)

    fig, ax = plt.subplots(figsize=(10, 3.6))
    eq = r["wfo"].cumsum() * 100
    ax.plot(eq.index, eq.values, color="#2f6f5e", lw=1.2, label="walk-forward (unseen years)")
    fz = disc.portfolio(frozen).cumsum() * 100
    ax.plot(fz.index, fz.values, color="#3a6fb0", lw=1, label="frozen setting (whole history, in-sample)")
    bl = pd.DataFrame(fam.trials).fillna(0).mean(axis=1).cumsum() * 100
    ax.plot(bl.index, bl.values, color="#8a877d", lw=1, label=f"all {len(labels)} settings blended")
    ax.axhline(0, color="grey", lw=0.6), ax.grid(alpha=0.3), ax.legend(fontsize=8)
    ax.set_ylabel("cumulative return, % of start"), ax.set_title("Gold, 0.5% risk per trade")
    chart2 = _png(fig)

    yrs = yearly(disc.portfolio(frozen))
    yl = yearly(base["long_daily"])
    year_rows = "".join(f"<tr><td>{y}</td><td>{yrs.get(y, 0):+.1f}%</td><td>{yl.get(y, 0):+.1f}%</td></tr>"
                        for y in yrs.index)
    trials = "".join(
        f"<tr><td style='text-align:left'>{html.escape(l)}</td><td>{st[l]['trades_yr']:.0f}</td>"
        f"<td>{_f(st[l]['r_mid'], sign=True)}</td><td>{_f(st[l]['r_net'], sign=True)}</td>"
        f"<td>{_f(st[l]['sharpe'])}</td><td>{st[l]['cost_yr']:.1f}%</td></tr>"
        for l in sorted(labels, key=lambda l: -st[l]["sharpe"]))
    picks = "".join(f"<tr><td>{a:%Y-%m-%d}</td><td>{b:%Y-%m-%d}</td><td style='text-align:left'>{html.escape(p)}</td></tr>"
                    for a, b, p in r["picks"])

    verdict = (f"<b>Verdict: {g}.</b> Walk-forward Sharpe on gold is <b>{r['wfo_sharpe']:.2f}</b> "
               f"(deflated Sharpe {r['dsr']:.2f}, PBO {r['pbo']:.2f}). {np.mean(mids > 0) * 100:.0f}% of settings "
               f"make money per trade before costs, {np.mean(nets > 0) * 100:.0f}% after. The frozen setting "
               f"averages {_f(real['r_net'], sign=True)}R a trade after costs and beats {pct:.0f}% of coin-flip "
               f"versions of itself; always-long on the same breakouts has Sharpe {long_s['sharpe']:.2f}.")
    prop = (f"<tr><td>{fit['trades_last_year']}</td><td>{fit['fit_share'] * 100:.0f}%</td>"
            f"<td>${fit['stop_median_last']:.1f}</td><td>${fit['stop_p90_last']:.1f}</td>"
            f"<td>{fit['per_week']:.1f}</td><td>{_f(fit['r_last'], sign=True)}R</td><td>${fit['usd_last']:+,.0f}</td>"
            f"<td>{fit.get('worst_day', float('nan')) * 100:.1f}%</td><td>{fit.get('max_dd', float('nan')) * 100:.1f}%</td>"
            f"<td>{fit.get('p_breach', float('nan')) * 100:.0f}%</td></tr>")
    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content='width=device-width,initial-scale=1'><title>Gold session breakout</title>
<style>{CSS}</style></head><body><main>
<h1>Gold session breakout (for the Alpha Direct copy alerts)</h1>
<p class=mut>Generated {date.today():%d %b %Y}. OANDA hourly bid/ask candles. Rules:
quant_lab/forex/strategies/gold_session.py. Theory and review guide: docs/theory/gold-paper-bot.md.</p>
<div class='card verdict'>{verdict}</div>
<h2>1. Discovery set</h2>
<table><thead><tr><th>Walk-forward Sharpe</th><th>WF return / yr</th><th>WF max DD</th><th>Naive best Sharpe</th>
<th>Median setting</th><th>All-settings blend</th><th>Deflated Sharpe</th><th>PBO</th></tr></thead>
<tbody><tr><td>{_f(r['wfo_sharpe'])}</td><td>{r['wfo_return_ann']:+.1f}%</td><td>{r['wfo_dd']:.0f}%</td>
<td>{_f(r['naive_sharpe'])}</td><td>{_f(r['median_trial_sharpe'])}</td><td>{_f(r['blend_sharpe'])}</td>
<td>{_f(r['dsr'])}</td><td>{_f(r['pbo'])}</td></tr></tbody></table>
<img alt='equity' src='{chart2}'>
<p class=mut>Frozen setting for the paper bot (the one walk-forward picked for the last window):
<code>{html.escape(frozen)}</code></p>
<h2>2. Baselines: does the range add anything?</h2>
<img alt='costs and baselines' src='{chart1}'>
<table><thead><tr><th>Version</th><th>Trades / yr</th><th>Avg R at mid</th><th>Avg R after costs</th><th>Sharpe</th>
<th>Return / yr</th><th>Max DD</th></tr></thead><tbody>{base_rows}</tbody></table>
<table><thead><tr><th>Year</th><th>Frozen setting</th><th>Always long</th></tr></thead><tbody>{year_rows}</tbody></table>
<h2>3. Untouched instruments</h2>
<table><thead><tr><th>Data</th><th>Trades / yr</th><th>Avg R at mid</th><th>Avg R after costs</th><th>Sharpe</th>
<th>Return / yr</th><th>Max DD</th><th>All-settings blend</th><th>Settings positive</th></tr></thead>
<tbody>{hold_rows}</tbody></table>
<h2>4. Prop fit: copied onto a $2,500 Alpha Direct account</h2>
<table><thead><tr><th>Trades, last 12 months</th><th>Stop fits 0.01 lot under $25</th><th>Median stop</th>
<th>90th pct stop</th><th>Copyable trades / week</th><th>Avg R (copied)</th><th>$ at $17.50 a trade</th>
<th>Worst day (10 yrs)</th><th>Max drawdown (10 yrs)</th><th>Fresh account breaks 5%/3% within a year</th></tr></thead>
<tbody>{prop}</tbody></table>
<p class=mut>Stops are in dollars per ounce at the time of each trade; 0.01 lot is taken as 1 ounce (a 100 oz
contract: check XAUUSD's contract size in Alpha's MT5). A copy needs stop x 1.1 (spread buffer) under $25, so stops
above about $22.70 are skipped. The 10-year columns size every trade at $17.50 whatever the price was then.
{fit['same_hour'] * 100:.0f}% of trades hit their stop or target inside the hour they were opened. Hourly candles
can't say how fast: a stop hit within 2 minutes of the entry would break Alpha's 2-minute average-trade rule only
if it happened often, and here it would need a $20+ move in under 2 minutes. Trades still open after their New York
entry date: {fit['overnight']} (the last one, cut by the end of the data).</p>
<h2>How to read this</h2>
<p><b>Avg R</b>: profit per trade in units of the amount risked; "at mid" is before the spread. Costs are the real
OANDA bid/ask spreads at each fill. Risk is 0.5% of $100k per trade. Grades as in the strategy comparison:
"Credible" needs walk-forward Sharpe above 0.5, deflated Sharpe above 0.9 and PBO below 0.3.</p>
<h2>Every setting (in-sample)</h2>
<table><thead><tr><th>test from</th><th>to</th><th style='text-align:left'>setting picked</th></tr></thead>{picks}</table>
<table><thead><tr><th style='text-align:left'>setting</th><th>trades/yr</th><th>avg R at mid</th>
<th>avg R after costs</th><th>Sharpe</th><th>costs/yr</th></tr></thead><tbody>{trials}</tbody></table>
</main></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(HERE / "data" / "oanda"))
    ap.add_argument("--out", default=str(HERE / "reports" / "gold_session.html"))
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count()))
    ap.add_argument("--idea", default="gold-session", help="id in strategy_search.json, for the progress bar")
    a = ap.parse_args(argv)
    data_dir = Path(a.data_dir)
    sets = settings()
    labels = [l for l, _ in sets]
    cls = GoldSessionBreakout
    total = len(sets) + a.seeds + 2 + sum(len(i) for _, i, _ in HOLDOUTS) * len(sets)
    prog = LabProgress(a.idea, total)

    with mp.Pool(a.workers) as pool:
        disc = Universe(*DISCOVERY)
        run_universe(disc, sets, data_dir, pool, cls, None, prog)
        if not disc.runs:
            raise SystemExit("no gold data: python fetch_forex_history.py --pairs XAU_USD --granularity H1")
        fam = as_family(disc, labels)
        frozen = fam.result["picks"][-1][2]
        params = dict(sets)[frozen]

        bl = Universe("baselines", disc.insts, disc.gran)
        extra = [(f"coin{s}", {**params, "flip": 0.5, "seed": s}) for s in range(1, a.seeds + 1)]
        extra += [("fade", {**params, "flip": 1.0}), ("long", {**params, "mode": "long"})]
        run_universe(bl, extra, data_dir, pool, cls, None, prog)
        base = {"coin": [bl.stats(f"coin{s}") for s in range(1, a.seeds + 1)],
                "fade": bl.stats("fade"), "long": bl.stats("long"), "long_daily": bl.portfolio("long")}

        holds = []
        for name, insts, gran in HOLDOUTS:
            u = Universe(name, insts, gran)
            run_universe(u, sets, data_dir, pool, cls, None, prog)
            holds.append(u)
    prog.finish()
    fit = prop_fit(params, data_dir)

    write(Path(a.out), disc, fam, frozen, base, holds, labels, fit)
    r = fam.result
    print(f"discovery: WF Sharpe {r['wfo_sharpe']:.2f}, DSR {r['dsr']:.2f}, PBO {r['pbo']:.2f}, "
          f"blend {r['blend_sharpe']:.2f}, median {r['median_trial_sharpe']:.2f}, naive {r['naive_sharpe']:.2f} "
          f"({r['naive_best']}), grade {grade(r)}")
    s = disc.stats(frozen)
    print(f"frozen: {frozen}: Sharpe {s['sharpe']:.2f}, R mid {s['r_mid']:+.3f}, R net {s['r_net']:+.3f}, "
          f"{s['trades_yr']:.0f} trades/yr, {s['ret_yr']:+.1f}%/yr, DD {s['dd']:.0f}%")
    coin = np.array([c["sharpe"] for c in base["coin"]])
    print(f"coin mean {coin.mean():.2f}, beat {(coin < s['sharpe']).mean() * 100:.0f}%; fade {base['fade']['sharpe']:.2f}; "
          f"long {base['long']['sharpe']:.2f} (R net {base['long']['r_net']:+.3f})")
    print("\nper setting: sharpe, R mid, R net, trades/yr")
    for lab in sorted(labels, key=lambda l: -disc.stats(l)["sharpe"]):
        t = disc.stats(lab)
        print(f"  {lab}: {t['sharpe']:+.2f} {t['r_mid']:+.3f} {t['r_net']:+.3f} {t['trades_yr']:.0f}")
    for u in holds:
        if u.runs:
            sh = [u.stats(l)["sharpe"] for l in labels]
            h = u.stats(frozen)
            print(f"{u.name}: frozen Sharpe {h['sharpe']:.2f} (R net {h['r_net']:+.3f}); best {max(sh):.2f}, "
                  f"{sum(x > 0 for x in sh)}/{len(sh)} positive")
    print("prop fit: " + ", ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}" for k, v in fit.items()))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
