#!/usr/bin/env python
"""Multi-asset trend following on OANDA CFDs (indices, commodities, bonds,
FX), daily bars, from the research shortlist (Moskowitz, Ooi & Pedersen
2012; Hurst, Ooi & Pedersen 2017).

    python multi_trend_lab.py --idea multi-asset-trend   # writes reports/multi_asset_trend.txt

Rules and cost model: quant_lab/forex/multi_trend.py.

1. **Grid**: look-back 21, 63, 126, 252 days or the 21/63/252 blend x
   rebalance weekly or monthly x universe all or without FX (20 settings).
   Walk-forward, deflated Sharpe, PBO.
2. **Baselines** for the walk-forward pick: always long with the same sizing
   (a "risk parity" hold), the reversed rule, random signs at each rebalance
   (30 seeds), each asset class alone, by year, first half vs second half,
   and with no financing markup.

Needs ``<INSTRUMENT>_D.csv`` in ``--data-dir`` (fetch_forex_history.py
--granularity D --days 7300); instruments without a file are skipped.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest_report import load_candles  # noqa: E402
from quant_lab.forex import multi_trend as T  # noqa: E402
from quant_lab.research.lab_progress import LabProgress  # noqa: E402
from strategy_lab import Family, analyse, ann_sharpe, grade, max_dd  # noqa: E402

HERE = Path(__file__).resolve().parent
ALL = list(T.INDICES) + T.COMMODITIES + T.BONDS + T.FX
N_SEEDS = 30


def settings():
    out = []
    for lb in (21, 63, 126, 252, "blend"):
        for rb in (5, 21):
            for uni in ("all", "no FX"):
                out.append((f"look-back {lb}, rebalance {'weekly' if rb == 5 else 'monthly'}, {uni}",
                            {"lookback": lb, "rebalance": rb, "uni": uni}))
    return out


def summary(name, r: pd.Series, cost: pd.Series = None) -> str:
    r = r.loc[r.ne(0).cumsum() > 0]
    if r.empty:
        return f"{name}: no trades"
    yrs = len(r) / T.TRADING_DAYS
    vol = r.std() * np.sqrt(T.TRADING_DAYS)
    k = 0.10 / vol if vol > 0 else np.nan
    s = (f"{name}: Sharpe {ann_sharpe(r):+.2f}, at 10% vol {r.mean() * k * T.TRADING_DAYS * 100:+.1f}%/yr, "
         f"max DD {max_dd(r * k):.0f}%, t {ann_sharpe(r) * np.sqrt(yrs):+.2f} over {yrs:.1f} yrs")
    if cost is not None:
        s += f", costs {cost.loc[r.index].mean() * k * T.TRADING_DAYS * 100:.1f}%/yr at 10% vol"
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(HERE / "data" / "oanda"))
    ap.add_argument("--out", default=str(HERE / "reports" / "multi_asset_trend.txt"))
    ap.add_argument("--idea", default="multi-asset-trend")
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    a = ap.parse_args(argv)
    frames: Dict[str, pd.DataFrame] = {}
    missing = []
    for s in ALL:
        if (Path(a.data_dir) / f"{s}_D.csv").exists():
            frames[s] = load_candles(s, "D", Path(a.data_dir))
        else:
            missing.append(s)
    if not frames:
        raise SystemExit(f"no *_D.csv files in {a.data_dir}")
    p = T.panel(frames)
    close = p["close"]
    out = [f"== Multi-asset trend, daily, {close.index[0]:%Y-%m-%d} to {close.index[-1]:%Y-%m-%d}, "
           f"{close.shape[1]} instruments" + (f" (missing: {', '.join(missing)})" if missing else "")]
    for cls in ("index", "commodity", "bond", "fx"):
        syms = [s for s in close if T.asset_class(s) == cls]
        out.append(f"  {cls}: " + ", ".join(f"{s} from {close[s].first_valid_index():%Y}" for s in syms))
    sets = settings()
    prog = LabProgress(a.idea, len(sets) + a.seeds + 10)
    no_fx = [s for s in close if T.asset_class(s) != "fx"]
    fam = Family("multi-asset trend", "time-series momentum across asset classes")
    res = {}
    for lab, q in sets:
        syms = None if q["uni"] == "all" else no_fx
        net, cost, w = T.book(p, q["lookback"], q["rebalance"], syms=syms)
        res[lab] = (net, cost, w)
        fam.trials[lab] = net
        fam.trades_per_year[lab] = float((w.diff().abs() > 0).sum().sum() / (len(w) / T.TRADING_DAYS))
        fam.cost_per_year[lab] = float(cost.mean() * T.TRADING_DAYS * 100)
        prog.advance(1, lab)
    analyse(fam)
    r = fam.result
    frozen = r["picks"][-1][2]
    q = dict(sets)[frozen]
    syms = None if q["uni"] == "all" else no_fx
    net, cost, w = res[frozen]
    out += [f"grid ({len(sets)} settings): WF Sharpe {r['wfo_sharpe']:.2f}, DSR {r['dsr']:.2f}, PBO {r['pbo']:.2f}, "
            f"blend {r['blend_sharpe']:.2f}, median {r['median_trial_sharpe']:.2f}, naive {r['naive_sharpe']:.2f}, "
            f"grade {grade(r)}",
            f"settings with Sharpe > 0: {sum(ann_sharpe(v[0]) > 0 for v in res.values())} of {len(res)}",
            "walk-forward picks: " + "; ".join(f"{a_:%Y-%m}: {c}" for a_, b, c in r["picks"]),
            summary("walk-forward (out of sample)", r["wfo"]),
            "", summary("frozen (last pick) " + frozen, net, cost)]
    live = net.loc[net.ne(0).cumsum() > 0]
    out.append("  by year (% at 10% vol): " + ", ".join(
        f"{y} {v.sum() * 0.10 / (live.std() * np.sqrt(T.TRADING_DAYS)) * 100:+.0f}" for y, v in live.groupby(live.index.year)))
    half = live.index[len(live) // 2]
    out.append("  " + summary(f"first half (to {half:%Y-%m})", live[live.index < half]))
    out.append("  " + summary("second half", live[live.index >= half]))
    for cls in ("index", "commodity", "bond", "fx"):
        cs = [s for s in close if T.asset_class(s) == cls and (syms is None or s in syms)]
        if cs:
            out.append("  " + summary(f"{cls} only ({len(cs)})", T.book(p, q["lookback"], q["rebalance"], syms=cs)[0]))
    prog.advance(4, "classes")
    for m in (0.0, 0.01):
        out.append("  " + summary(f"markup {m * 100:.0f}% on everything (default 2.5%, FX 1%)",
                                  T.book(p, q["lookback"], q["rebalance"], syms=syms,
                                         markup={"index": m, "commodity": m, "bond": m, "fx": m})[0]))
    out.append("  " + summary("always long, same sizing", T.book(p, q["lookback"], q["rebalance"], "long", syms=syms)[0]))
    out.append("  " + summary("reversed rule", T.book(p, q["lookback"], q["rebalance"], "fade", syms=syms)[0]))
    rng = np.random.default_rng(5)
    rs = []
    for k in range(a.seeds):
        rs.append(ann_sharpe(T.book(p, q["lookback"], q["rebalance"], "coin", syms=syms, rng=rng)[0]))
        prog.advance(1, f"random {k}")
    out.append(f"  random signs at each rebalance ({a.seeds} seeds): mean Sharpe {np.mean(rs):+.2f} "
               f"(5-95%: {np.percentile(rs, 5):+.2f} to {np.percentile(rs, 95):+.2f}); rule beats "
               f"{np.mean(np.array(rs) < ann_sharpe(net)) * 100:.0f}%")
    out += ["", "-- every setting: Sharpe, cost %/yr (raw sizing), trades/yr"]
    for lab in sorted(res, key=lambda k: -ann_sharpe(res[k][0])):
        out.append(f"  {lab}: {ann_sharpe(res[lab][0]):+.2f} {fam.cost_per_year[lab]:.2f} {fam.trades_per_year[lab]:.0f}")
    prog.finish()
    text = "\n".join(out)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
