#!/usr/bin/env python
"""Does Sequential SMT (ES vs NQ divergence across consecutive quarters) have an edge?

    python lse_convert.py                                   # once: data/lse/ES_1min.csv, NQ_1min.csv, YM_1min.csv
    python ssmt_lab.py --idea smt-quarterly                 # writes reports/ssmt.html

Rules: quant_lab/futures/ssmt.py. Split a cycle (day, 6-hour session or 90
minutes, New York time) into four quarters. In each quarter, watch the low and
high of the quarter just before it. When one index takes out that level and
the other doesn't, trade the reversal.

Same bar as every other test (see docs/strategy-scoreboard.md):

1. **Discovery set**: 10 years of 1-minute ES and NQ futures (London
   Strategic Edge). 48 settings: cycle (day/session/90m) x entry (on the
   sweep / after the sweeping index closes back inside) x traded index (the
   one that swept / the one that held) x target (2R / other side of the
   previous quarter) x higher-timeframe bias filter (off / on). Anchored
   walk-forward, deflated Sharpe, PBO, median setting, blend.
2. **Costs**: one tick plus $4.50 a round trip on full-size contracts (ES 0.34
   points, NQ 0.475, YM 1.9), charged as R per trade.
3. **Baselines** for the setting walk-forward picks last:
   * **random times**: same direction, index and quarter number, stop and
     target distances in ATR units, but the entry minute is drawn at random
     from a random cycle (30 seeds). Does the divergence pick better moments
     than chance?
   * **sweeps without SMT**: the same rules when *both* indices took out
     the level. Does the divergence add anything over a plain sweep?
   * **random quarter pairs**: compare each quarter with the one two back
     (Q1 vs Q3, Q2 vs Q4) instead of the one just before it.
   * coin-flip direction (30 seeds) and every trade reversed.
   * by quarter pair (is Q3 to Q4 the strongest?) and bias on/off.
4. **Untouched pair**: every setting on Dow vs S&P (YM vs ES).
5. **Before the news**: SSMT in the 90 minutes before 08:30 New York
   (07:00-08:30 split into 22.5-minute quarters), held to 09:30, on CPI and
   jobs-report days vs every other weekday. Release dates come from
   ``data/macro/calendar.csv`` (``python fetch_macro_data.py --only calendar``).
"""

from __future__ import annotations

import argparse
import html
import sys
import time as _time
from datetime import date
from pathlib import Path
from typing import Dict, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest_report import CSS, _png  # noqa: E402
from lse_convert import FEES_FULL, cost_points  # noqa: E402
from quant_lab.core.wfo import param_grid  # noqa: E402
from quant_lab.futures import ssmt as S  # noqa: E402
from quant_lab.research.lab_progress import LabProgress  # noqa: E402
from strategy_lab import Family, _label, analyse, ann_sharpe, grade  # noqa: E402

HERE = Path(__file__).resolve().parent
GRID = {
    "cycle": ["day", "session", "90m"],
    "entry": ["now", "confirm"],
    "trade": ["swept", "held"],
    "target": ["rr2", "range"],
    "bias": ["none", "htf"],
}
COSTS = {"ES": cost_points(0.25, 50.0, FEES_FULL), "NQ": cost_points(0.25, 20.0, FEES_FULL),
         "YM": cost_points(1.0, 5.0, FEES_FULL)}
RISK = 0.005          # of equity per trade
N_SEEDS = 30
NEWS = ("CPI", "Non-farm payrolls")


def load(data_dir: Path, short: str) -> pd.DataFrame:
    path = data_dir / f"{short}_1min.csv"
    if not path.exists():
        raise SystemExit(f"missing {path}: put the LSE raw files in data/lse/raw and run python lse_convert.py")
    d = pd.read_csv(path, parse_dates=["datetime"]).set_index("datetime")
    d.index = pd.DatetimeIndex(d.index).tz_localize("UTC")
    return d[["open", "high", "low", "close"]].astype(float)


class Runner:
    """Caches the sweep events per (cycle, entry, lag) for one pair."""

    def __init__(self, pair: S.Pair):
        self.pair = pair
        self.ev: Dict[Tuple[str, str, int], S.Events] = {}
        self.days = pd.bdate_range(pd.Timestamp(pair.trading_date(np.array([0]))[0]),
                                   pd.Timestamp(pair.trading_date(np.array([pair.n - 1]))[0]))
        self.years = len(self.days) / 252

    def events(self, cycle: str, entry: str, lag: int = 1) -> S.Events:
        k = (cycle, entry, lag)
        if k not in self.ev:
            self.ev[k] = S.sweep_events(self.pair, cycle, lag=lag, entry=entry)
        return self.ev[k]

    def trades(self, p: dict, which: str = "smt", lag: int = 1) -> S.Trades:
        ev = self.events(p["cycle"], p["entry"], lag)
        return S.build_trades(self.pair, ev, S.pick(ev, which), trade=p["trade"], target=p["target"],
                              bias=p["bias"], cycle=p["cycle"])

    def score(self, t: S.Trades) -> dict:
        r_mid = S.simulate(self.pair, t) if len(t) else np.array([])
        r_net = r_mid - (S.cost_r(self.pair, t) if len(t) else 0.0)
        s = S.summary(r_mid, r_net, self.years)
        daily = S.daily_returns(self.pair, t, r_net, RISK, self.days)
        s["sharpe"] = ann_sharpe(daily) if len(t) > 1 else float("nan")
        s["ret_yr"] = float(daily.sum() / self.years * 100)
        s.update(daily=daily, r_mid_arr=r_mid, r_net_arr=r_net, trades=t)
        return s


def _fmt(x, d=3, sign=True):
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def line(name: str, s: dict) -> str:
    return (f"{name}: n {s['n']} ({s['per_year']:.0f}/yr), R mid {_fmt(s['r_mid'])}, R net {_fmt(s['r_net'])}, "
            f"win {_fmt(s['win'] * 100 if s['n'] else np.nan, 0, False)}%, t {_fmt(s['t'], 2)}, "
            f"Sharpe {_fmt(s.get('sharpe', np.nan), 2)}")


def row(name: str, s: dict) -> str:
    return (f"<tr><th>{html.escape(name)}</th><td>{s['n']}</td><td>{s['per_year']:.0f}</td><td>{_fmt(s['r_mid'])}</td>"
            f"<td>{_fmt(s['r_net'])}</td><td>{_fmt(s['win'] * 100 if s['n'] else np.nan, 0, False)}%</td>"
            f"<td>{_fmt(s['t'], 2)}</td><td>{_fmt(s.get('sharpe', np.nan), 2)}</td></tr>")


HEAD = ("<thead><tr><th>Version</th><th>Trades</th><th>/ yr</th><th>Avg R at mid</th><th>Avg R after costs</th>"
        "<th>Win</th><th>t (net)</th><th>Sharpe</th></tr></thead>")


def sub(s: dict, mask: np.ndarray, years: float) -> dict:
    return S.summary(s["r_mid_arr"][mask], s["r_net_arr"][mask], years)


def news_dates(path: Path) -> set:
    from quant_lab.forex.macro.calendar import EventCalendar
    cal = EventCalendar.from_csv(path)
    return {pd.Timestamp(e.ts).tz_convert(S.NY).normalize().tz_localize(None)
            for e in cal.events if e.name in NEWS}


def news_test(run: Runner, p: dict, cal_path: Path, rng: np.random.Generator, seeds: int) -> dict:
    """SSMT in 07:00-08:30 New York, held to 09:30 at most: news days vs other days."""
    if not cal_path.exists():
        return {"skipped": f"no {cal_path} (python fetch_macro_data.py --only calendar)"}
    nd = news_dates(cal_path)
    q = {**p, "cycle": "news", "bias": "none"}
    ev = run.events("news", p["entry"])
    t = S.build_trades(run.pair, ev, S.pick(ev, "smt"), trade=q["trade"], target=q["target"], cycle="news")
    s = run.score(t)
    day = pd.DatetimeIndex(run.pair.trading_date(t.e)) if len(t) else pd.DatetimeIndex([])
    is_news = np.array([d in nd for d in day], dtype=bool)
    # direction of the release move: 08:30 open to 09:00 close of the traded index
    w0 = (run.pair.wall[t.e] // 1440) * 1440
    b830 = np.searchsorted(run.pair.wall, w0 + S.NEWS_END)
    b900 = np.searchsorted(run.pair.wall, w0 + S.NEWS_END + 30) - 1
    ok = (b830 < run.pair.n) & (b900 > b830)
    b830, b900 = np.minimum(b830, run.pair.n - 1), np.maximum(b900, 0)
    o = np.vstack([m.o for m in run.pair.m])
    c = np.vstack([m.c for m in run.pair.m])
    move = c[t.k, b900] - o[t.k, b830]
    hit = (np.sign(move) == t.d) & ok
    all_days = set(run.days)
    n_news_days = len(nd & all_days)
    n_other_days = len(all_days) - n_news_days
    yrs = run.years
    out = {"news": sub(s, is_news, yrs), "other": sub(s, ~is_news, yrs),
           "news_days": n_news_days, "other_days": n_other_days,
           "news_signal_share": float(len(set(day[is_news])) / max(n_news_days, 1)),
           "other_signal_share": float(len(set(day[~is_news])) / max(n_other_days, 1)),
           "news_dir_hit": float(hit[is_news & ok].mean()) if (is_news & ok).any() else np.nan,
           "other_dir_hit": float(hit[~is_news & ok].mean()) if (~is_news & ok).any() else np.nan}
    # the news-day trades again, at random minutes of the same window on random days
    rmids = []
    tn = t.subset(is_news)
    for _ in range(seeds):
        rt = S.random_times(run.pair, ev, tn, rng)
        rmids.append(S.simulate(run.pair, rt).mean() if len(rt) else np.nan)
    out["news_random_r_mid"] = float(np.nanmean(rmids)) if rmids else np.nan
    out["news_beat_random"] = float(np.nanmean(np.array(rmids) < out["news"]["r_mid"])) if rmids else np.nan
    return out


def write(path: Path, ctx: dict) -> None:
    r = ctx["fam"].result
    g = grade(r)
    real = ctx["real"]
    rnd = ctx["random"]
    verdict = (f"<b>Verdict: {g}.</b> Walk-forward Sharpe <b>{r['wfo_sharpe']:.2f}</b>, deflated Sharpe "
               f"{r['dsr']:.2f}, PBO {r['pbo']:.2f}. {ctx['pos_mid']:.0f}% of settings make money per trade before "
               f"costs, {ctx['pos_net']:.0f}% after. The frozen setting averages {_fmt(real['r_mid'])}R at mid; "
               f"the same trades at random minutes average {_fmt(rnd['r_mid'])}R (it beats {rnd['beat'] * 100:.0f}% "
               f"of {rnd['seeds']} seeds). Sweeps without SMT: {_fmt(ctx['nosmt']['r_mid'])}R.")
    base = "".join(row(n, s) for n, s in ctx["base_rows"])
    quart = "".join(row(n, s) for n, s in ctx["quarter_rows"])
    hold = "".join(row(n, s) for n, s in ctx["hold_rows"])
    news = ctx["news"]
    if "skipped" in news:
        news_html = f"<p class=mut>Skipped: {html.escape(news['skipped'])}</p>"
    else:
        news_html = (f"<table>{HEAD}<tbody>{row('CPI / jobs days', news['news'])}{row('Other weekdays', news['other'])}"
                     f"</tbody></table><p>Days with an SSMT signal before 08:30: {news['news_signal_share'] * 100:.0f}% "
                     f"of {news['news_days']} news days vs {news['other_signal_share'] * 100:.0f}% of "
                     f"{news['other_days']} other days. Trade direction matched the 08:30-09:00 move "
                     f"{_fmt(news['news_dir_hit'] * 100, 0, False)}% of the time on news days vs "
                     f"{_fmt(news['other_dir_hit'] * 100, 0, False)}% on other days. The news-day trades moved to random "
                     f"minutes of the same window on random days: {_fmt(news['news_random_r_mid'])}R at mid.</p>")
    trials = "".join(f"<tr><td style='text-align:left'>{html.escape(l)}</td><td>{s['per_year']:.0f}</td>"
                     f"<td>{_fmt(s['r_mid'])}</td><td>{_fmt(s['r_net'])}</td><td>{_fmt(s['sharpe'], 2)}</td></tr>"
                     for l, s in sorted(ctx["stats"].items(), key=lambda kv: -np.nan_to_num(kv[1]["sharpe"], nan=-9)))
    picks = "".join(f"<tr><td>{a:%Y-%m-%d}</td><td>{b:%Y-%m-%d}</td><td style='text-align:left'>{html.escape(p)}</td></tr>"
                    for a, b, p in r["picks"])
    fig, ax = plt.subplots(figsize=(10, 3.6))
    eq = r["wfo"].cumsum() * 100
    ax.plot(eq.index, eq.values, color="#2f6f5e", lw=1.2, label="walk-forward (unseen years)")
    bl = pd.DataFrame(ctx["fam"].trials).fillna(0).mean(axis=1).cumsum() * 100
    ax.plot(bl.index, bl.values, color="#8a877d", lw=1, label="all settings blended")
    ax.axhline(0, color="grey", lw=0.6), ax.grid(alpha=0.3), ax.legend(fontsize=8)
    ax.set_ylabel("cumulative return, % of start"), ax.set_title("ES + NQ, 0.5% risk per trade")
    chart = _png(fig)
    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content='width=device-width,initial-scale=1'><title>Sequential SMT</title>
<style>{CSS}</style></head><body><main>
<h1>Sequential SMT on ES and NQ futures</h1>
<p class=mut>Generated {date.today():%d %b %Y}. {ctx['span']}. Rules: quant_lab/futures/ssmt.py.
Theory and review guide: docs/theory/strategy-ssmt.md.</p>
<div class='card verdict'>{verdict}</div>
<h2>1. Discovery set (ES + NQ)</h2>
<table><thead><tr><th>Walk-forward Sharpe</th><th>WF return / yr</th><th>WF max DD</th><th>Naive best Sharpe</th>
<th>Median setting</th><th>All-settings blend</th><th>Deflated Sharpe</th><th>PBO</th></tr></thead>
<tbody><tr><td>{r['wfo_sharpe']:.2f}</td><td>{r['wfo_return_ann']:+.1f}%</td><td>{r['wfo_dd']:.0f}%</td>
<td>{r['naive_sharpe']:.2f}</td><td>{r['median_trial_sharpe']:.2f}</td><td>{r['blend_sharpe']:.2f}</td>
<td>{r['dsr']:.2f}</td><td>{r['pbo']:.2f}</td></tr></tbody></table>
<img alt='walk-forward equity' src='{chart}'>
<p class=mut>Frozen setting (walk-forward's last pick): <code>{html.escape(ctx['frozen'])}</code></p>
<h2>2. Baselines</h2>
<table>{HEAD}<tbody>{base}</tbody></table>
<h2>3. By quarter pair</h2>
<table>{HEAD}<tbody>{quart}</tbody></table>
<h2>4. Untouched pair: Dow vs S&amp;P (YM vs ES)</h2>
<table>{HEAD}<tbody>{hold}</tbody></table>
<p>{ctx['hold_note']}</p>
<h2>5. Before the news (07:00-08:30 New York)</h2>
{news_html}
<h2>Walk-forward picks</h2>
<table><thead><tr><th>test from</th><th>to</th><th style='text-align:left'>setting picked</th></tr></thead>{picks}</table>
<h2>Every setting (in-sample)</h2>
<table><thead><tr><th style='text-align:left'>setting</th><th>trades/yr</th><th>avg R at mid</th>
<th>avg R after costs</th><th>Sharpe</th></tr></thead><tbody>{trials}</tbody></table>
</main></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(HERE / "data" / "lse"))
    ap.add_argument("--calendar", default=str(HERE / "data" / "macro" / "calendar.csv"))
    ap.add_argument("--out", default=str(HERE / "reports" / "ssmt.html"))
    ap.add_argument("--idea", default="smt-quarterly", help="id in strategy_search.json, for the progress bar")
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    a = ap.parse_args(argv)
    t0 = _time.time()
    data_dir = Path(a.data_dir)
    sets = [(_label(p), p) for p in param_grid(GRID)]
    prog = LabProgress(a.idea, 2 * len(sets) + 4)
    rng = np.random.default_rng(7)

    prog.set_stage("loading ES and NQ")
    es, nq = load(data_dir, "ES"), load(data_dir, "NQ")
    run = Runner(S.make_pair(nq, es, ["NQ", "ES"], [COSTS["NQ"], COSTS["ES"]]))
    span = f"{run.pair.utc[0]:%Y-%m-%d} to {run.pair.utc[-1]:%Y-%m-%d}, {run.pair.n:,} common 1-minute bars"
    print(span, file=sys.stderr)

    fam = Family("Sequential SMT", "ES vs NQ")
    stats = {}
    for lab, p in sets:
        s = run.score(run.trades(p))
        stats[lab] = s
        fam.trials[lab] = s["daily"]
        fam.trades_per_year[lab] = s["per_year"]
        fam.cost_per_year[lab] = float(np.sum(S.cost_r(run.pair, s["trades"])) * RISK * 100 / run.years) if s["n"] else 0.0
        prog.advance(1, f"discovery: {lab}")
        print(f"  {lab}: {s['n']} trades, R mid {_fmt(s['r_mid'])}, R net {_fmt(s['r_net'])} "
              f"({_time.time() - t0:.0f}s)", file=sys.stderr)
    analyse(fam)
    r = fam.result
    frozen = r["picks"][-1][2]
    fp = dict(sets)[frozen]
    real = stats[frozen]

    # ---- baselines on the frozen setting
    prog.set_stage("baselines")
    ft = real["trades"]
    ev = run.events(fp["cycle"], fp["entry"])
    rand_mid, rand_net, rand_sh = [], [], []
    for _ in range(a.seeds):
        rs = run.score(S.random_times(run.pair, ev, ft, rng))
        rand_mid.append(rs["r_mid"]), rand_net.append(rs["r_net"]), rand_sh.append(rs["sharpe"])
    coin = [run.score(S.redirect(ft, rng.choice([-1, 1], size=len(ft)))) for _ in range(a.seeds)]
    rev = run.score(S.redirect(ft, -ft.d))
    nosmt = run.score(run.trades(fp, which="nosmt"))
    lag2 = run.score(run.trades(fp, lag=2))
    lag1_late = sub(real, real["trades"].q >= 2, run.years)
    longs, shorts = sub(real, ft.d == 1, run.years), sub(real, ft.d == -1, run.years)
    other_bias = run.score(run.trades({**fp, "bias": "htf" if fp["bias"] == "none" else "none"}))
    rnd = {"r_mid": float(np.nanmean(rand_mid)), "r_net": float(np.nanmean(rand_net)),
           "sharpe": float(np.nanmean(rand_sh)), "beat": float(np.mean(np.array(rand_mid) < real["r_mid"])),
           "seeds": a.seeds}
    coin_s = {"n": real["n"], "per_year": real["per_year"], "r_mid": float(np.mean([c["r_mid"] for c in coin])),
              "r_net": float(np.mean([c["r_net"] for c in coin])), "win": float(np.mean([c["win"] for c in coin])),
              "t": np.nan, "sharpe": float(np.mean([c["sharpe"] for c in coin]))}
    rnd_row = {"n": real["n"], "per_year": real["per_year"], "r_mid": rnd["r_mid"], "r_net": rnd["r_net"],
               "win": np.nan, "t": np.nan, "sharpe": rnd["sharpe"]}
    base_rows = [("SSMT (frozen setting)", real), (f"Random entry minute, same quarter number ({a.seeds} seeds, mean)", rnd_row),
                 ("Sweeps without SMT (both indices swept)", nosmt), (f"Coin-flip direction ({a.seeds} seeds, mean)", coin_s),
                 ("Every trade reversed", rev), ("SSMT, quarters 3-4 only (Q2 to Q3, Q3 to Q4)", lag1_late),
                 ("Random quarter pairs (Q1 vs Q3, Q2 vs Q4)", lag2), ("SSMT, buys only", longs), ("SSMT, sells only", shorts),
                 (f"SSMT, bias filter {'on' if fp['bias'] == 'none' else 'off'}", other_bias)]
    prog.advance(2)

    # ---- by quarter pair, for each cycle with the frozen setting's other choices
    quarter_rows = []
    names = {1: "Q1 to Q2", 2: "Q2 to Q3", 3: "Q3 to Q4"}
    for cyc in GRID["cycle"]:
        s = stats[_label({**fp, "cycle": cyc})]
        for qq in (1, 2, 3):
            quarter_rows.append((f"{cyc}: {names[qq]}", sub(s, s["trades"].q == qq, run.years)))

    # ---- untouched pair: YM vs ES
    prog.set_stage("holdout: YM vs ES")
    hold_rows, hold_note = [], "Skipped: no YM_1min.csv."
    try:
        ym = load(data_dir, "YM")
        hr = Runner(S.make_pair(ym, es, ["YM", "ES"], [COSTS["YM"], COSTS["ES"]]))
        hs = {lab: hr.score(hr.trades(p)) for lab, p in sets}
        hold_rows = [("Frozen setting", hs[frozen])]
        pos = sum(np.nan_to_num(s["r_net"]) > 0 for s in hs.values())
        pos_mid = sum(np.nan_to_num(s["r_mid"]) > 0 for s in hs.values())
        hold_note = (f"{pos} of {len(hs)} settings make money after costs, {pos_mid} before. "
                     f"All-settings blend Sharpe {ann_sharpe(pd.DataFrame({l: s['daily'] for l, s in hs.items()}).mean(axis=1)):.2f}.")
    except SystemExit as exc:
        hold_note = f"Skipped: {exc}"
    prog.advance(1)

    # ---- before the news
    prog.set_stage("before-the-news sub-test")
    news = news_test(run, fp, Path(a.calendar), rng, a.seeds)
    prog.advance(1)
    prog.finish()

    mids = np.array([np.nan_to_num(s["r_mid"]) for s in stats.values()])
    nets = np.array([np.nan_to_num(s["r_net"]) for s in stats.values()])
    ctx = {"fam": fam, "frozen": frozen, "real": real, "random": rnd, "nosmt": nosmt, "base_rows": base_rows,
           "quarter_rows": quarter_rows, "hold_rows": hold_rows, "hold_note": hold_note, "news": news,
           "stats": stats, "span": span, "pos_mid": float((mids > 0).mean() * 100), "pos_net": float((nets > 0).mean() * 100)}
    write(Path(a.out), ctx)

    print(span)
    print(f"discovery: WF Sharpe {r['wfo_sharpe']:.2f}, DSR {r['dsr']:.2f}, PBO {r['pbo']:.2f}, blend {r['blend_sharpe']:.2f}, "
          f"median {r['median_trial_sharpe']:.2f}, naive {r['naive_sharpe']:.2f} ({r['naive_best']}), grade {grade(r)}")
    print(f"settings positive: {ctx['pos_mid']:.0f}% at mid, {ctx['pos_net']:.0f}% after costs")
    print(f"frozen: {frozen}")
    for n, s in base_rows:
        print("  " + line(n, s))
    print(f"  random minute: beat {rnd['beat'] * 100:.0f}% of seeds")
    print("by quarter pair:")
    for n, s in quarter_rows:
        print("  " + line(n, s))
    print("holdout YM vs ES: " + hold_note)
    for n, s in hold_rows:
        print("  " + line(n, s))
    if "skipped" in news:
        print("news: " + news["skipped"])
    else:
        print("news: " + line("CPI/NFP days", news["news"]) + " | " + line("other days", news["other"]))
        print(f"  signal days: news {news['news_signal_share'] * 100:.0f}% of {news['news_days']}, other "
              f"{news['other_signal_share'] * 100:.0f}% of {news['other_days']}; direction hit 08:30-09:00 news "
              f"{_fmt(news['news_dir_hit'] * 100, 0, False)}%, other {_fmt(news['other_dir_hit'] * 100, 0, False)}%; "
              f"random minute on news days R mid {_fmt(news['news_random_r_mid'])} (beat {_fmt(news['news_beat_random'] * 100, 0, False)}%)")
    print("WF picks: " + "; ".join(f"{a_:%Y-%m}..{b_:%Y-%m} {p}" for a_, b_, p in r["picks"]))
    print("per setting: trades/yr, R mid, R net, Sharpe")
    for lab, s in sorted(stats.items(), key=lambda kv: -np.nan_to_num(kv[1]["sharpe"], nan=-9)):
        print(f"  {lab}: {s['per_year']:.0f} {_fmt(s['r_mid'])} {_fmt(s['r_net'])} {_fmt(s['sharpe'], 2)}")
    print(f"wrote {a.out} in {_time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
