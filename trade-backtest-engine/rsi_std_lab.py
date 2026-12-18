#!/usr/bin/env python
"""Does RSI + rising standard deviation momentum have an edge on gold?

    python fetch_forex_history.py --pairs XAU_USD --granularity M1,M5,M15 --days 2920
    python rsi_std_lab.py --idea gold-rsi-std          # writes reports/rsi_std.html

Rules: quant_lab/forex/rsi_std.py. Praise's hand-traded gold setup: RSI
spiking up through 70 with the standard deviation of price rising means buy;
RSI falling with the standard deviation rising means sell. Market entry on the
next bar, stop 1 x ATR(14), target 1.5R, out after 60 minutes, one trade at a
time.

Same bar as every other test (see docs/strategy-scoreboard.md):

1. **Grid**: RSI level 60/65/70 (sells mirror it at 40/35/30) x STD window
   20/50 x timeframe 1/5/15 minutes = 18 settings, on the period all three
   timeframes cover. Anchored walk-forward, deflated Sharpe, PBO, median
   setting, blend.
2. **Costs**: OANDA's real bid/ask at every fill, so R after costs includes
   the spread; R at mid is the same trades without it.
3. **Baselines** for the setting walk-forward picks last: the same number of
   trades at random bars (30 seeds), coin-flip direction at the real signal
   bars, every trade reversed, RSI without the STD filter, RSI with *falling*
   STD, buys only vs random buys (gold rose a lot in these years).
4. **Prop account view**: the frozen setting with fixed $2 and $6 stops at
   0.03 lots (3 oz), with trading stopped for the day once gold has lost $25
   (Alpha Direct's per-asset limit).
"""

from __future__ import annotations

import argparse
import html
import sys
import time as _time
from datetime import date
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest_report import CSS, load_candles  # noqa: E402
from quant_lab.core.wfo import param_grid  # noqa: E402
from quant_lab.forex import rsi_std as R  # noqa: E402
from quant_lab.research.lab_progress import LabProgress  # noqa: E402
from strategy_lab import Family, _label, analyse, ann_sharpe, grade  # noqa: E402

HERE = Path(__file__).resolve().parent
INST = "XAU_USD"
GRID = {"tf": ["M1", "M5", "M15"], "level": [60, 65, 70], "std_n": [20, 50]}
MINUTES = {"M1": 1, "M5": 5, "M15": 15}
FIXED = {"rise": 3, "stop_atr": 1.0, "rr": 1.5, "max_minutes": 60}
RISK = 0.005
N_SEEDS = 30
LOTS, DAY_LIMIT = 0.03, 25.0
SESSIONS = [("Asia 22-07 UTC", 22, 7), ("London 07-12", 7, 12), ("New York 12-17", 12, 17), ("Late 17-22", 17, 22)]


def stats(t: R.Trades, years: float, days: pd.DatetimeIndex, book: R.Book) -> dict:
    n = len(t)
    if n == 0:
        return {"n": 0, "per_year": 0.0, "r_mid": np.nan, "r_net": np.nan, "win": np.nan, "t": np.nan,
                "sharpe": np.nan, "daily": pd.Series(0.0, index=days)}
    d = pd.Series(t.r_net * RISK, index=(book.ts[t.e] - pd.Timedelta(seconds=1)).normalize().tz_localize(None))
    daily = d.groupby(level=0).sum().reindex(days, fill_value=0.0)
    sd = t.r_net.std(ddof=1) if n > 1 else np.nan
    return {"n": n, "per_year": n / years, "r_mid": float(t.r_mid.mean()), "r_net": float(t.r_net.mean()),
            "win": float((t.r_net > 0).mean()), "t": float(t.r_net.mean() / sd * np.sqrt(n)) if sd else np.nan,
            "sharpe": ann_sharpe(daily), "daily": daily}


def subset(t: R.Trades, mask: np.ndarray) -> R.Trades:
    return R.Trades(*(getattr(t, f)[mask] for f in ("sig", "e", "x", "d", "risk", "r_net", "r_mid")))


def _f(x, d=3, sign=True):
    if x is None or not np.isfinite(x):
        return "n/a"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def line(name, s):
    return (f"{name}: n {s['n']} ({s['per_year']:.0f}/yr), R mid {_f(s['r_mid'])}, R net {_f(s['r_net'])}, "
            f"win {_f(s['win'] * 100, 0, False)}%, t {_f(s['t'], 2)}, Sharpe {_f(s['sharpe'], 2)}")


def row(name, s):
    return (f"<tr><th>{html.escape(name)}</th><td>{s['n']}</td><td>{s['per_year']:.0f}</td><td>{_f(s['r_mid'])}</td>"
            f"<td>{_f(s['r_net'])}</td><td>{_f(s['win'] * 100, 0, False)}%</td><td>{_f(s['t'], 2)}</td>"
            f"<td>{_f(s['sharpe'], 2)}</td></tr>")


HEAD = ("<thead><tr><th>Version</th><th>Trades</th><th>/ yr</th><th>Avg R at mid</th><th>Avg R after spread</th>"
        "<th>Win</th><th>t</th><th>Sharpe</th></tr></thead>")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(HERE / "data" / "oanda"))
    ap.add_argument("--out", default=str(HERE / "reports" / "rsi_std.html"))
    ap.add_argument("--idea", default="gold-rsi-std")
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    a = ap.parse_args(argv)
    t0 = _time.time()
    data_dir = Path(a.data_dir)
    sets = [(_label(p), p) for p in param_grid(GRID)]
    prog = LabProgress(a.idea, len(sets) + 3)
    rng = np.random.default_rng(11)

    prog.set_stage("loading gold candles")
    frames = {tf: load_candles(INST, tf, data_dir) for tf in GRID["tf"]}
    start = max(f.index[0] for f in frames.values())
    end = min(f.index[-1] for f in frames.values())
    frames = {tf: f.loc[start:end] for tf, f in frames.items()}
    books = {tf: R.Book.from_frame(f, MINUTES[tf]) for tf, f in frames.items()}
    days = pd.bdate_range(start.tz_localize(None).normalize(), end.tz_localize(None).normalize())
    years = len(days) / 252
    span = f"{start:%Y-%m-%d} to {end:%Y-%m-%d} ({years:.1f} years), bars: " + \
        ", ".join(f"{tf} {b.n:,}" for tf, b in books.items())
    print(span, file=sys.stderr)
    spread = {tf: float(np.nanmedian(f["ask_close"] - f["bid_close"])) for tf, f in frames.items()}

    fam = Family("Gold RSI + rising STD", "XAU_USD")
    st: Dict[str, dict] = {}
    trades: Dict[str, R.Trades] = {}
    for lab, p in sets:
        b = books[p["tf"]]
        sig = R.signals(frames[p["tf"]], level=p["level"], std_n=p["std_n"], rise=FIXED["rise"])
        t = R.simulate(b, sig, stop_atr=FIXED["stop_atr"], rr=FIXED["rr"], max_minutes=FIXED["max_minutes"])
        s = stats(t, years, days, b)
        st[lab], trades[lab] = s, t
        fam.trials[lab] = s["daily"]
        fam.trades_per_year[lab] = s["per_year"]
        fam.cost_per_year[lab] = float((t.r_mid - t.r_net).sum() * RISK * 100 / years) if len(t) else 0.0
        prog.advance(1, f"grid: {lab}")
        print(f"  {lab}: {line('', s)} ({_time.time() - t0:.0f}s)", file=sys.stderr)
    analyse(fam)
    r = fam.result
    frozen = r["picks"][-1][2]
    fp = dict(sets)[frozen]
    b, fr, ft, real = books[fp["tf"]], frames[fp["tf"]], trades[frozen], st[frozen]
    run = lambda sig, **k: stats(R.simulate(b, sig, **{**{x: FIXED[x] for x in ("stop_atr", "rr", "max_minutes")}, **k}),  # noqa: E731
                                 years, days, b)

    # ---- baselines
    prog.set_stage("baselines")
    real_sig = np.zeros(b.n, dtype=np.int64)
    real_sig[ft.sig] = ft.d
    rand = [run(R.random_signals(b.n, len(ft), ft.d, rng)) for _ in range(a.seeds)]
    coin = [run(np.where(real_sig != 0, rng.choice([-1, 1], size=b.n), 0)) for _ in range(a.seeds)]
    rev = run(-real_sig)
    no_std = run(R.signals(fr, level=fp["level"], std_n=fp["std_n"], use_std=False))
    sig_all = R.signals(fr, level=fp["level"], std_n=fp["std_n"], use_std=False)
    sd = fr["close"].rolling(fp["std_n"]).std()
    falling = (sd < sd.shift(FIXED["rise"])).to_numpy()
    std_down = run(np.where(falling, sig_all, 0))
    longs, shorts = stats(subset(ft, ft.d == 1), years, days, b), stats(subset(ft, ft.d == -1), years, days, b)
    rand_long = [run(R.random_signals(b.n, int((ft.d == 1).sum()), np.array([1]), rng)) for _ in range(a.seeds)]

    def mean_of(lst, name):
        return {"n": lst[0]["n"], "per_year": lst[0]["per_year"], "r_mid": float(np.nanmean([x["r_mid"] for x in lst])),
                "r_net": float(np.nanmean([x["r_net"] for x in lst])), "win": float(np.nanmean([x["win"] for x in lst])),
                "t": np.nan, "sharpe": float(np.nanmean([x["sharpe"] for x in lst]))}
    beat = float(np.mean([x["r_mid"] < real["r_mid"] for x in rand]))
    base_rows = [("RSI + rising STD (frozen)", real), (f"Random bars, same count ({a.seeds} seeds, mean)", mean_of(rand, "")),
                 (f"Coin-flip direction at the same bars ({a.seeds} seeds)", mean_of(coin, "")),
                 ("Every trade reversed", rev), ("RSI cross, no STD filter", no_std), ("RSI cross with falling STD", std_down),
                 ("Buys only", longs), (f"Random buys, same count ({a.seeds} seeds)", mean_of(rand_long, "")), ("Sells only", shorts)]
    prog.advance(1)

    # ---- sessions and years
    hours = ((b.ts[ft.e] - pd.Timedelta(seconds=1)).hour).to_numpy()
    sess_rows = []
    for name, h0, h1 in SESSIONS:
        m = ((hours >= h0) | (hours < h1)) if h0 > h1 else ((hours >= h0) & (hours < h1))
        sess_rows.append((name, stats(subset(ft, m), years, days, b)))
    yrs = (b.ts[ft.e] - pd.Timedelta(seconds=1)).year.to_numpy()
    year_rows = [(str(y), stats(subset(ft, yrs == y), 1.0, days, b)) for y in np.unique(yrs)]

    # ---- prop account view: fixed dollar stops, 0.03 lots, $25 daily limit on gold
    prog.set_stage("prop account view")
    sig_f = R.signals(fr, level=fp["level"], std_n=fp["std_n"], rise=FIXED["rise"])
    prop = []
    for stop in (2.0, 6.0, None):
        t = R.simulate(b, sig_f, stop_price=stop, stop_atr=FIXED["stop_atr"], rr=FIXED["rr"], max_minutes=FIXED["max_minutes"])
        dd = R.daily_dollars(b, t, LOTS, day_limit=DAY_LIMIT)
        free = R.daily_dollars(b, t, LOTS)
        prop.append({"stop": "1 x ATR" if stop is None else f"${stop:.0f}", "n": len(t),
                     "risk_usd": float(np.mean(t.risk) * LOTS * 100) if len(t) else np.nan,
                     "r_net": float(t.r_net.mean()) if len(t) else np.nan,
                     "usd_month": float(dd.sum() / years / 12) if len(dd) else 0.0,
                     "usd_month_nolimit": float(free.sum() / years / 12) if len(free) else 0.0,
                     "worst_day": float(free.min()) if len(free) else 0.0,
                     "limit_days": float((free <= -DAY_LIMIT).mean() * 100) if len(free) else 0.0})
    prog.advance(1)
    prog.finish()

    mids = np.array([np.nan_to_num(s["r_mid"]) for s in st.values()])
    nets = np.array([np.nan_to_num(s["r_net"]) for s in st.values()])
    g = grade(r)

    # ---- report
    verdict = (f"<b>Verdict: {g}.</b> Walk-forward Sharpe <b>{r['wfo_sharpe']:.2f}</b>, deflated Sharpe {r['dsr']:.2f}, "
               f"PBO {r['pbo']:.2f}. {(mids > 0).mean() * 100:.0f}% of settings make money per trade before the spread, "
               f"{(nets > 0).mean() * 100:.0f}% after. The frozen setting averages {_f(real['r_mid'])}R at mid vs "
               f"{_f(mean_of(rand, '')['r_mid'])}R for the same number of trades at random bars (beats {beat * 100:.0f}%).")
    prop_rows = "".join(f"<tr><th>{p['stop']}</th><td>{p['n']}</td><td>${p['risk_usd']:.2f}</td><td>{_f(p['r_net'])}</td>"
                        f"<td>${p['usd_month']:+.0f}</td><td>${p['usd_month_nolimit']:+.0f}</td><td>${p['worst_day']:.0f}</td>"
                        f"<td>{p['limit_days']:.0f}%</td></tr>" for p in prop)
    trials = "".join(f"<tr><td style='text-align:left'>{html.escape(l)}</td><td>{s['per_year']:.0f}</td><td>{_f(s['r_mid'])}</td>"
                     f"<td>{_f(s['r_net'])}</td><td>{_f(s['sharpe'], 2)}</td></tr>"
                     for l, s in sorted(st.items(), key=lambda kv: -np.nan_to_num(kv[1]["sharpe"], nan=-9)))
    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content='width=device-width,initial-scale=1'><title>Gold RSI and STD</title>
<style>{CSS}</style></head><body><main>
<h1>Gold: RSI + rising standard deviation</h1>
<p class=mut>Generated {date.today():%d %b %Y}. OANDA XAU/USD bid/ask candles, {html.escape(span)}. Median spread:
{", ".join(f"{tf} ${v:.2f}" for tf, v in spread.items())}. Rules: quant_lab/forex/rsi_std.py. Theory: docs/theory/strategy-gold-rsi-std.md.</p>
<div class='card verdict'>{verdict}</div>
<h2>1. Grid</h2>
<table><thead><tr><th>Walk-forward Sharpe</th><th>Naive best</th><th>Median setting</th><th>Blend</th><th>Deflated Sharpe</th><th>PBO</th></tr></thead>
<tbody><tr><td>{r['wfo_sharpe']:.2f}</td><td>{r['naive_sharpe']:.2f}</td><td>{r['median_trial_sharpe']:.2f}</td>
<td>{r['blend_sharpe']:.2f}</td><td>{r['dsr']:.2f}</td><td>{r['pbo']:.2f}</td></tr></tbody></table>
<p class=mut>Frozen setting (walk-forward's last pick): <code>{html.escape(frozen)}</code></p>
<h2>2. Baselines</h2><table>{HEAD}<tbody>{"".join(row(n, s) for n, s in base_rows)}</tbody></table>
<h2>3. By session and year</h2><table>{HEAD}<tbody>{"".join(row(n, s) for n, s in sess_rows + year_rows)}</tbody></table>
<h2>4. On a $2.5k prop account (0.03 lots, $25 daily limit on gold)</h2>
<table><thead><tr><th>Stop</th><th>Trades</th><th>Avg $ risk</th><th>Avg R after spread</th><th>$ / month with limit</th>
<th>$ / month no limit</th><th>Worst day</th><th>Days at limit</th></tr></thead><tbody>{prop_rows}</tbody></table>
<h2>Every setting</h2><table><thead><tr><th style='text-align:left'>setting</th><th>trades/yr</th><th>R mid</th><th>R net</th><th>Sharpe</th></tr></thead>
<tbody>{trials}</tbody></table></main></body></html>"""
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(page, encoding="utf-8")

    print(span)
    print("median spread: " + ", ".join(f"{tf} ${v:.2f}" for tf, v in spread.items()))
    print(f"grid: WF Sharpe {r['wfo_sharpe']:.2f}, DSR {r['dsr']:.2f}, PBO {r['pbo']:.2f}, blend {r['blend_sharpe']:.2f}, "
          f"median {r['median_trial_sharpe']:.2f}, naive {r['naive_sharpe']:.2f} ({r['naive_best']}), grade {g}")
    print(f"settings positive: {(mids > 0).mean() * 100:.0f}% at mid, {(nets > 0).mean() * 100:.0f}% after spread")
    print(f"frozen: {frozen}; random bars beaten: {beat * 100:.0f}%")
    for n, s in base_rows:
        print("  " + line(n, s))
    print("sessions / years:")
    for n, s in sess_rows + year_rows:
        print("  " + line(n, s))
    print(f"prop view (0.03 lots, ${DAY_LIMIT:.0f}/day limit):")
    for p in prop:
        print(f"  stop {p['stop']}: n {p['n']}, avg risk ${p['risk_usd']:.2f}, R net {_f(p['r_net'])}, "
              f"$/month {p['usd_month']:+.0f} (no limit {p['usd_month_nolimit']:+.0f}), worst day ${p['worst_day']:.0f}, "
              f"days at limit {p['limit_days']:.0f}%")
    print("WF picks: " + "; ".join(f"{x:%Y-%m}..{y:%Y-%m} {p}" for x, y, p in r["picks"]))
    print("per setting: trades/yr, R mid, R net, Sharpe")
    for lab, s in sorted(st.items(), key=lambda kv: -np.nan_to_num(kv[1]["sharpe"], nan=-9)):
        print(f"  {lab}: {s['per_year']:.0f} {_f(s['r_mid'])} {_f(s['r_net'])} {_f(s['sharpe'], 2)}")
    print(f"wrote {a.out} in {_time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
