#!/usr/bin/env python
"""Research-shortlist anomalies on OANDA CFDs, each with walk-forward,
deflated Sharpe, PBO and random baselines, then combinations of them.

    python anomaly_lab.py --idea anomalies      # writes reports/anomalies.txt

Families (rules in quant_lab/forex/anomalies.py):

1. Turn of the month on 10 index CFDs, 20 years of daily bars: long the last
   1-2 days of a month to the first 2-4 days of the next, optional 200-day
   trend filter (12 settings). Baselines: random windows of the same length
   each month, always long.
2. IBS / RSI(2) mean reversion on US cash-session bars built from 5-minute
   data (NAS100 + SPX500, holdouts US30, DAX), with and without a 200-day
   trend filter (16 settings). Baselines: the same positions shifted to
   random dates, always long.
3. Volatility-managed index and gold (SPX500, NAS100, US30, DE30, XAU),
   20 years daily: weight = target / variance or volatility, 1 or 3 month
   window, cap 1x or 2x (8 settings). Baseline: plain buy-and-hold scaled to
   the same average exposure.
4. FX carry across the G8 currencies, 20 years daily: long the 1-3 highest
   rates, short the lowest, weekly or monthly, optional 3-month momentum
   filter (12 settings). Baselines: random rankings, reversed.
5. Pre-FOMC drift (2018-2026, 5-minute): long 14:00 New York the day before
   the statement to 13:50 on the day. Baseline: the same window on random
   non-FOMC days.
6. Combinations: every mix of trend, carry, turn of month and vol-managed
   (fixed textbook settings, not the grid winners), inverse-volatility
   weights from trailing data (15 mixes).

All costs: bid/ask on every change, OANDA financing (reference rate + 2.5%
admin fee on index CFDs minus dividends; tom-next + 1% on FX and gold;
futures-based CFDs 2.5%).
"""

from __future__ import annotations

import argparse
import itertools
import sys
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest_report import load_candles  # noqa: E402
from quant_lab.forex import anomalies as A  # noqa: E402
from quant_lab.forex import multi_trend as T  # noqa: E402
from quant_lab.forex import news_gold as G  # noqa: E402
from quant_lab.forex.momentum import daily_rates  # noqa: E402
from quant_lab.research.lab_progress import LabProgress  # noqa: E402
from strategy_lab import Family, analyse, ann_sharpe, grade, max_dd  # noqa: E402

HERE = Path(__file__).resolve().parent
N_SEEDS = 30
TD = T.TRADING_DAYS


def line(name, r: pd.Series) -> str:
    r = r.loc[r.ne(0).cumsum() > 0]
    if len(r) < 20:
        return f"{name}: too few days"
    yrs = len(r) / TD
    vol = r.std() * np.sqrt(TD)
    k = 0.10 / vol if vol > 0 else np.nan
    return (f"{name}: Sharpe {ann_sharpe(r):+.2f}, {r.mean() * TD * 100:+.2f}%/yr raw, at 10% vol "
            f"{r.mean() * k * TD * 100:+.1f}%/yr, max DD {max_dd(r * k):.0f}%, t {ann_sharpe(r) * np.sqrt(yrs):+.2f}, {yrs:.1f} yrs")


def run_family(title, trials: Dict[str, pd.Series], out, tpy=None):
    fam = Family(title, title)
    for k, v in trials.items():
        fam.trials[k] = v
        fam.trades_per_year[k] = (tpy or {}).get(k, 0.0)
        fam.cost_per_year[k] = 0.0
    analyse(fam)
    r = fam.result
    frozen = r["picks"][-1][2]
    out += ["", f"== {title}",
            f"grid ({len(trials)} settings): WF Sharpe {r['wfo_sharpe']:.2f}, DSR {r['dsr']:.2f}, PBO {r['pbo']:.2f}, "
            f"blend {r['blend_sharpe']:.2f}, median {r['median_trial_sharpe']:.2f}, naive {r['naive_sharpe']:.2f}, "
            f"grade {grade(r)}",
            f"settings with Sharpe > 0: {sum(ann_sharpe(v) > 0 for v in trials.values())} of {len(trials)}",
            "walk-forward picks: " + "; ".join(f"{a_:%Y-%m}: {c}" for a_, b, c in r["picks"]),
            line("walk-forward (out of sample)", r["wfo"]),
            line("frozen (last pick) " + frozen, trials[frozen])]
    s = trials[frozen]
    s = s.loc[s.ne(0).cumsum() > 0]
    out.append("  by year (% raw): " + ", ".join(f"{y} {v.sum() * 100:+.1f}" for y, v in s.groupby(s.index.year)))
    return fam, frozen


def eq_weight(series):
    df = pd.DataFrame(series).fillna(0.0)
    live = df.ne(0).cumsum().gt(0)
    return (df.sum(axis=1) / live.sum(axis=1).replace(0, np.nan)).fillna(0.0)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(HERE / "data" / "oanda"))
    ap.add_argument("--out", default=str(HERE / "reports" / "anomalies.txt"))
    ap.add_argument("--idea", default="anomalies")
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    a = ap.parse_args(argv)
    dd = Path(a.data_dir)
    prog = LabProgress(a.idea, 100)
    out = ["== Research-shortlist anomalies on OANDA CFDs"]
    rng = np.random.default_rng(3)

    # ---------------------------------------------------------- daily data
    names = [s for s in list(T.INDICES) + T.COMMODITIES + T.BONDS + T.FX if (dd / f"{s}_D.csv").exists()]
    frames = {s: load_candles(s, "D", dd) for s in names}
    P = T.panel(frames)
    close, half = P["close"], P["half_spread"]
    out.append(f"daily: {close.index[0]:%Y-%m-%d} to {close.index[-1]:%Y-%m-%d}, {len(names)} instruments")
    idx = close.index
    trade_day = (idx - pd.Timedelta(days=1)).tz_localize(None)       # bar closing 00:00 UTC belongs to the day before
    rates = daily_rates(idx, T.RATES_LONG)
    indices = [s for s in T.INDICES if s in close]
    fund = {s: A.index_funding(idx, s, rates) for s in indices}
    prog.advance(5, "data")

    # ----------------------------------------------------- 1. turn of month
    tom = {}
    for st in (1, 2):
        for en in (2, 3, 4):
            for flt in (False, True):
                legs = {}
                for s in indices:
                    c = close[s].dropna()
                    w = A.turn_of_month_weight(pd.DatetimeIndex(trade_day[close[s].notna()]), st, en)
                    w.index = c.index
                    if flt:
                        w = w * (c > c.rolling(200, min_periods=200).mean()).astype(float)
                    legs[s] = A.hold_returns(c, half[s], w, fund[s])
                tom[f"TOM -{st}..+{en}{', above 200d MA' if flt else ''}"] = eq_weight(legs).reindex(idx, fill_value=0)
    fam, frozen = run_family("1. Turn of the month (10 index CFDs, equal weight)", tom, out)
    st, en = int(frozen.split("-")[1][0]), int(frozen.split("+")[1][0])
    flt = "200d" in frozen
    days_in = st + en
    lg = {s: A.hold_returns(close[s].dropna(), half[s], pd.Series(1.0, index=close[s].dropna().index), fund[s]) for s in indices}
    out.append("  " + line("always long, same indices (pays financing every night)", eq_weight(lg)))
    rs = []
    for k in range(a.seeds):
        legs = {}
        for s in indices:
            c = close[s].dropna()
            td = pd.DatetimeIndex(trade_day[close[s].notna()])
            per = td.to_period("M")
            pos = pd.Series(np.arange(len(td)), index=td).groupby(per).transform(lambda v: v - v.min()).to_numpy()
            n_m = pd.Series(1, index=td).groupby(per).transform("size").to_numpy()
            off = pd.Series(rng.integers(3, 14, size=len(per.unique())), index=per.unique()).reindex(per).to_numpy()
            earn = (pos >= off) & (pos < off + days_in) & (n_m > off + days_in)
            w = pd.Series(earn.astype(float), index=c.index).shift(-1).fillna(0.0)
            if flt:
                w = w * (c > c.rolling(200, min_periods=200).mean()).astype(float)
            legs[s] = A.hold_returns(c, half[s], w, fund[s])
        rs.append(ann_sharpe(eq_weight(legs)))
    out.append(f"  random {days_in}-day windows mid-month ({a.seeds} seeds): mean Sharpe {np.mean(rs):+.2f} "
               f"(5-95% {np.percentile(rs, 5):+.2f} to {np.percentile(rs, 95):+.2f}); TOM beats {np.mean(np.array(rs) < ann_sharpe(tom[frozen])) * 100:.0f}%")
    for s in indices:
        c = close[s].dropna()
        w = A.turn_of_month_weight(pd.DatetimeIndex(trade_day[close[s].notna()]), st, en)
        w.index = c.index
        out.append("    " + line(s, A.hold_returns(c, half[s], w, fund[s])))
    out.append("  " + line("same windows, no financing (what the papers measure)", eq_weight(
        {s: A.hold_returns(close[s].dropna(), half[s], pd.Series(A.turn_of_month_weight(
            pd.DatetimeIndex(trade_day[close[s].notna()]), st, en).to_numpy(), index=close[s].dropna().index),
            fund[s] * 0) for s in indices})))
    prog.advance(15, "turn of month")

    # ------------------------------------------------ 2. IBS / RSI(2), M5
    sess = {}
    for s in ("NAS100_USD", "SPX500_USD", "US30_USD", "DE30_EUR"):
        if (dd / f"{s}_M5.csv").exists():
            sess[s] = A.session_bars(load_candles(s, "M5", dd), s)
    if {"NAS100_USD", "SPX500_USD"} <= set(sess):
        def mr(s, rule, ent, mx, ma, shift=0, early=False, spread_x=1.0):
            b = sess[s]
            w = A.mean_reversion_weight(b, rule, ent, 0.7 if rule == "ibs" else 70, mx, ma, early)
            if shift:
                w = pd.Series(np.roll(w.to_numpy(), shift), index=w.index)
            hs = (b["ask_close"] - b["bid_close"]) / b["close"] / 2 * spread_x
            f = A.index_funding(pd.DatetimeIndex(b.index).tz_localize("UTC"), s)
            f.index = b.index
            return A.hold_returns(b["close"], hs, w, f), w
        grid = {}
        for rule, ents in (("ibs", (0.1, 0.2)), ("rsi", (5, 10))):
            for ent in ents:
                for mx in (3, 10):
                    for ma in (False, True):
                        grid[f"{rule} < {ent}, max {mx}d{', above 200d MA' if ma else ''}"] = (rule, ent, mx, ma)
        trials = {k: eq_weight({s: mr(s, *v)[0] for s in ("NAS100_USD", "SPX500_USD")}) for k, v in grid.items()}
        out.append("")
        out.append(f"cash-session bars: " + ", ".join(f"{s} {b.index[0]:%Y-%m-%d}..{b.index[-1]:%Y-%m-%d} ({len(b)})" for s, b in sess.items()))
        fam, frozen = run_family("2. IBS / RSI(2) mean reversion (NAS100 + SPX500 cash sessions)", trials, out)
        v = grid[frozen]
        inmkt = np.mean([mr(s, *v)[1].mean() for s in ("NAS100_USD", "SPX500_USD")])
        out.append(f"  time in market {inmkt * 100:.0f}%")
        lgm = eq_weight({s: A.hold_returns(sess[s]["close"], (sess[s]["ask_close"] - sess[s]["bid_close"]) / sess[s]["close"] / 2,
                                           pd.Series(1.0, index=sess[s].index),
                                           pd.Series(A.index_funding(pd.DatetimeIndex(sess[s].index).tz_localize("UTC"), s).to_numpy(), index=sess[s].index))
                         for s in ("NAS100_USD", "SPX500_USD")})
        out.append("  " + line("always long, same indices", lgm))
        rs = [ann_sharpe(eq_weight({s: mr(s, *v, shift=int(rng.integers(20, len(sess[s]) - 20)))[0]
                                    for s in ("NAS100_USD", "SPX500_USD")})) for _ in range(a.seeds)]
        out.append(f"  same positions shifted to random dates ({a.seeds} seeds): mean Sharpe {np.mean(rs):+.2f} "
                   f"(5-95% {np.percentile(rs, 5):+.2f} to {np.percentile(rs, 95):+.2f}); rule beats {np.mean(np.array(rs) < ann_sharpe(trials[frozen])) * 100:.0f}%")
        for s in ("US30_USD", "DE30_EUR"):
            if s in sess:
                out.append("    holdout " + line(s, mr(s, *v)[0]))
        best_any = {k: ann_sharpe(t) for k, t in trials.items()}
        out.append("  every setting: " + "; ".join(f"{k} {x:+.2f}" for k, x in sorted(best_any.items(), key=lambda z: -z[1])))
        # 2b: decide on the 15:55 bar, trade at the 16:00 close (no peeking at the price you fill at)
        trials_e = {k: eq_weight({s: mr(s, *v, early=True)[0] for s in ("NAS100_USD", "SPX500_USD")}) for k, v in grid.items()}
        fam, frozen_e = run_family("2b. IBS / RSI(2), decided at 15:55, filled at the 16:00 close", trials_e, out)
        ve = grid[frozen_e]
        out.append("  " + line("same, spread x2", eq_weight({s: mr(s, *ve, early=True, spread_x=2.0)[0] for s in ("NAS100_USD", "SPX500_USD")})))
        rs = [ann_sharpe(eq_weight({s: mr(s, *ve, shift=int(rng.integers(20, len(sess[s]) - 20)), early=True)[0]
                                    for s in ("NAS100_USD", "SPX500_USD")})) for _ in range(a.seeds)]
        out.append(f"  same positions shifted to random dates ({a.seeds} seeds): mean Sharpe {np.mean(rs):+.2f} "
                   f"(5-95% {np.percentile(rs, 5):+.2f} to {np.percentile(rs, 95):+.2f}); rule beats {np.mean(np.array(rs) < ann_sharpe(trials_e[frozen_e])) * 100:.0f}%")
        for s in ("NAS100_USD", "SPX500_USD", "US30_USD", "DE30_EUR"):
            if s in sess:
                rr_, ww_ = mr(s, *ve, early=True)
                out.append(f"    {'holdout ' if s in ('US30_USD', 'DE30_EUR') else ''}" + line(s, rr_) + f", {int((ww_.diff() > 0).sum())} trades")
        out.append("  every setting: " + "; ".join(f"{k} {ann_sharpe(t):+.2f}" for k, t in sorted(trials_e.items(), key=lambda z: -ann_sharpe(z[1]))))
        ibs_fixed = eq_weight({s: mr(s, "ibs", 0.2, 10, False, early=True)[0] for s in ("NAS100_USD", "SPX500_USD")})
    prog.advance(25, "ibs")

    # ------------------------------------------------- 3. vol-managed
    vm_syms = [s for s in ("SPX500_USD", "NAS100_USD", "US30_USD", "DE30_EUR", "XAU_USD") if s in close]

    def vfund(s):
        if s == "XAU_USD":
            return pd.Series(rates["USD"].fillna(0).to_numpy() / 100 + 0.01, index=idx)
        return fund[s]

    def vm(s, kind, win, cap):
        c = close[s].dropna()
        w = A.vol_managed_weight(c, kind, win, 0.15, cap, 21)
        return A.hold_returns(c, half[s], w, vfund(s)), w
    vtr = {}
    for kind in ("var", "vol"):
        for win in (21, 63):
            for cap in (1.0, 2.0):
                vtr[f"vol-managed 1/{kind}, {win}d, cap {cap:g}x"] = eq_weight({s: vm(s, kind, win, cap)[0] for s in vm_syms}).reindex(idx, fill_value=0)
    fam, frozen = run_family(f"3. Volatility-managed long ({', '.join(vm_syms)}, equal weight)", vtr, out)
    kind = frozen.split("1/")[1].split(",")[0]
    win = int(frozen.split(", ")[1][:-1])
    cap = float(frozen.split("cap ")[1][:-1])
    plain = {}
    for s in vm_syms:
        r_m, w = vm(s, kind, win, cap)
        c = close[s].dropna()
        avg = float(w[w > 0].mean())
        r_p = A.hold_returns(c, half[s], pd.Series(avg, index=c.index), vfund(s))
        plain[s] = r_p
        out.append(f"    {s}: managed Sharpe {ann_sharpe(r_m):+.2f} vs buy-and-hold at the same {avg:.2f}x {ann_sharpe(r_p):+.2f}")
    out.append("  " + line("buy-and-hold, same average exposure, equal weight", eq_weight(plain)))
    prog.advance(15, "vol managed")

    # ------------------------------------------------------- 4. FX carry
    fxp = [p for p, _ in A.G8_LEGS.values() if p in close]
    fx_close = close[fxp]
    ctr = {}
    for n in (1, 2, 3):
        for rb in (5, 21):
            for mf in (0, 63):
                w = A.fx_carry_weights(fx_close, rates, n, rb, mf)
                ctr[f"carry top/bottom {n}, {'weekly' if rb == 5 else 'monthly'}{', 3m momentum filter' if mf else ''}"] = A.fx_book(fx_close, half, w, rates)
    fam, frozen = run_family("4. FX carry (G8 via USD pairs)", ctr, out)
    n = int(frozen.split("bottom ")[1][0])
    rb = 5 if "weekly" in frozen else 21
    mf = 63 if "momentum" in frozen else 0
    w = A.fx_carry_weights(fx_close, rates, n, rb, mf)
    out.append("  " + line("reversed (short carry)", A.fx_book(fx_close, half, -w, rates)))
    rs = []
    for k in range(a.seeds):
        noise = pd.DataFrame(rng.normal(size=(len(idx) // 21 + 1, rates.shape[1])), columns=rates.columns)
        fake = noise.loc[noise.index.repeat(21)].iloc[:len(idx)]
        fake.index = idx
        rs.append(ann_sharpe(A.fx_book(fx_close, half, A.fx_carry_weights(fx_close, fake, n, rb, mf), rates)))
    out.append(f"  random rankings ({a.seeds} seeds): mean Sharpe {np.mean(rs):+.2f} (5-95% {np.percentile(rs, 5):+.2f} to "
               f"{np.percentile(rs, 95):+.2f}); carry beats {np.mean(np.array(rs) < ann_sharpe(ctr[frozen])) * 100:.0f}%")
    prog.advance(15, "carry")

    # ------------------------------------------------------- 5. pre-FOMC
    try:
        ev = G.load_events()
        fomc = pd.DatetimeIndex(ev.loc[ev["name"] == "FOMC", "ts"]).tz_convert(G.NY).tz_localize(None).normalize()
    except Exception as e:  # pragma: no cover
        fomc = pd.DatetimeIndex([])
        out.append(f"no FOMC dates: {e}")
    m5 = {s: load_candles(s, "M5", dd) for s in ("SPX500_USD", "NAS100_USD", "US30_USD") if (dd / f"{s}_M5.csv").exists()}
    if m5 and len(fomc):
        out += ["", "== 5. Pre-FOMC drift (long 14:00 NY the day before -> 13:50 on the day)"]
        allw = {}
        for s, df in m5.items():
            t = A.window_trades(df, s, fomc)
            bd = pd.bdate_range(df.index[0].tz_convert(G.NY).tz_localize(None).normalize(),
                                df.index[-1].tz_convert(G.NY).tz_localize(None).normalize())
            pool = bd.difference(fomc)
            base = []
            for k in range(a.seeds):
                rt = A.window_trades(df, s, pd.DatetimeIndex(rng.choice(pool, size=len(t), replace=False)))
                base.append(rt["bps_net"].mean())
            tt = t["bps_net"].mean() / t["bps_net"].std() * np.sqrt(len(t)) if len(t) > 2 else np.nan
            out.append(f"  {s}: {len(t)} FOMC days, bps mid {t['bps_mid'].mean():+.1f}, net {t['bps_net'].mean():+.1f}, "
                       f"t {tt:+.2f}, win {(t['bps_net'] > 0).mean() * 100:.0f}%; random non-FOMC days net {np.mean(base):+.1f} "
                       f"(5-95% {np.percentile(base, 5):+.1f} to {np.percentile(base, 95):+.1f})")
            out.append("    by year (bps net): " + ", ".join(f"{y} {v.sum():+.0f} ({len(v)})" for y, v in t["bps_net"].groupby(t.index.year)))
    prog.advance(10, "fomc")

    # ------------------------------------------------------- 6. combos
    ibs_comp = locals().get("ibs_fixed")
    comp = {
        "trend": T.book(P, "blend", 21)[0],
        "carry": A.fx_book(fx_close, half, A.fx_carry_weights(fx_close, rates, 2, 21, 0), rates),
        "turn of month": tom["TOM -1..+3"],
        "vol-managed": vtr["vol-managed 1/var, 21d, cap 2x"],
    }
    df = pd.DataFrame(comp).fillna(0.0)
    df = df.loc[df.ne(0).all(axis=1).cumsum() > 0]
    inv = 1 / df.rolling(252, min_periods=126).std().shift(1)
    out += ["", "-- components (fixed textbook settings, not grid winners)"]
    for k in comp:
        out.append("  " + line(k, df[k]))
    out.append("  correlations: " + ", ".join(f"{a_}/{b_} {df[a_].corr(df[b_]):+.2f}" for a_, b_ in itertools.combinations(comp, 2)))
    mixes = {}
    for r_ in range(1, len(comp) + 1):
        for sub in itertools.combinations(comp, r_):
            wts = inv[list(sub)]
            wts = wts.div(wts.sum(axis=1), axis=0)
            mixes[" + ".join(sub)] = (df[list(sub)] * wts).sum(axis=1).fillna(0.0)
    fam, frozen = run_family("6. Combinations (inverse-vol weights, trailing year)", mixes, out)
    out.append("  every mix: " + "; ".join(f"{k} {ann_sharpe(v):+.2f}" for k, v in sorted(mixes.items(), key=lambda z: -ann_sharpe(z[1]))))
    if ibs_comp is not None:
        # IBS (fixed textbook setting: IBS < 0.2, out above 0.7 or after 10 days, decided at 15:55) with the others, 2019+
        ib = ibs_comp.copy()
        ib.index = pd.DatetimeIndex(ib.index).tz_localize("UTC") + pd.Timedelta(days=1)   # session day -> 00:00 UTC label
        d2 = pd.concat([df, ib.rename("IBS")], axis=1).fillna(0.0)
        d2 = d2.loc[d2["IBS"].ne(0).cumsum() > 0]
        d2 = d2.loc[: ib.index[-1]]
        inv2 = 1 / d2.rolling(252, min_periods=126).std().shift(1)
        out += ["", f"-- with IBS ({d2.index[0]:%Y-%m} to {d2.index[-1]:%Y-%m}, IBS fixed at < 0.2 / 10 days, decided at 15:55)",
                "  correlations with IBS: " + ", ".join(f"{k} {d2['IBS'].corr(d2[k]):+.2f}" for k in comp)]
        mixes2 = {}
        for sub in (["IBS"], ["IBS", "vol-managed"], ["IBS", "carry"], ["IBS", "turn of month"], ["IBS", "carry", "vol-managed"],
                    ["IBS", "carry", "turn of month", "vol-managed"], ["vol-managed"]):
            wts = inv2[sub].div(inv2[sub].sum(axis=1), axis=0)
            mixes2[" + ".join(sub)] = (d2[sub] * wts).sum(axis=1).fillna(0.0)
        for k, v in mixes2.items():
            out.append("  " + line(k, v.loc[v.ne(0).cumsum() > 0]))
    prog.advance(15, "combos")
    prog.finish()

    text = "\n".join(out)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
