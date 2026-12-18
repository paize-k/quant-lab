#!/usr/bin/env python
"""Does a "trade memory" (look up the most similar past trades first) improve a strategy?

    python memory_lab.py --idea trade-memory          # writes reports/memory.html

Idea: Jesse Rutkowski's TikTok (Dec 2026), an AI trader that embeds every past
trade as a vector and, before a new trade, pulls up the closest past trades to
decide. Rules: quant_lab/research/trade_memory.py (k-nearest-neighbour filter).

It's a filter on top of a strategy, so it is tested on two:

* **ORB** ``or15 breakout range rr2`` (the paper bot's setting) on S&P and
  Nasdaq 5-minute bars (``--orb-dir``, default the 10-year LSE futures files).
  This strategy has a small edge already. Can memory pick its better trades?
* **Gold RSI 70 + rising STD** on 15-minute XAU/USD (``--gold-dir``), the
  frozen setting from the gold test, which has no edge. Can memory rescue it?

Each trade's "embedding" is built only from bars before its entry, signed by
the trade's direction: last-hour and last-day move, distance from the 20-bar
average and position in the day's range (all in ATRs), short/long volatility
ratio, plus time of day in the "+time" variants.

Per strategy, 12 variants: k = 10/25/50 neighbours x take if their mean R
> 0 or > 0.1 x features market / market+time. Scored only after the first
200 trades (the memory's warm-up). Anchored walk-forward, deflated Sharpe and
PBO over the 12, and baselines for the frozen variant: the same take rate at
random (30 seeds), the same search with shuffled past outcomes (30 seeds),
and "take if the last k trades made money" with no similarity at all.
"""

from __future__ import annotations

import argparse
import sys
import time as _time
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest_report import _bars, load_candles  # noqa: E402
from quant_lab.core.wfo import param_grid  # noqa: E402
from quant_lab.forex import rsi_std as RS  # noqa: E402
from quant_lab.forex.config import get_pair  # noqa: E402
from quant_lab.forex.engine import run_backtest  # noqa: E402
from quant_lab.forex.strategies.orb import OpeningRangeBreakout  # noqa: E402
from quant_lab.research import trade_memory as M  # noqa: E402
from quant_lab.research.lab_progress import LabProgress  # noqa: E402
from strategy_lab import EQ0, RATES, Family, _label, analyse, ann_sharpe, grade  # noqa: E402

HERE = Path(__file__).resolve().parent
GRID = {"k": [10, 25, 50], "thr": [0.0, 0.1], "feat": ["market", "market+time"]}
ORB = {"or_minutes": 15, "mode": "breakout", "stop": "range", "rr": 2.0}
GOLD = {"level": 70, "std_n": 50}
RISK, WARMUP, N_SEEDS = 0.005, 200, 30


def features(df: pd.DataFrame, bar: np.ndarray, d: np.ndarray, minutes: int) -> np.ndarray:
    """Direction-signed market state at the last bar known before each entry."""
    c = df["close"].to_numpy(float)
    a = RS.atr(df).to_numpy()
    h1, dn = max(1, 60 // minutes), max(2, 390 // minutes)
    sma = df["close"].rolling(20).mean().to_numpy()
    ret = df["close"].pct_change()
    vr = (ret.rolling(h1 + 2).std() / ret.rolling(dn).std()).to_numpy()
    hi = df["high"].rolling(dn).max().to_numpy()
    lo = df["low"].rolling(dn).min().to_numpy()
    b = np.clip(bar, dn, len(c) - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        pos = (c[b] - lo[b]) / (hi[b] - lo[b]) - 0.5
        X = np.column_stack([d * (c[b] - c[b - h1]) / a[b], d * (c[b] - c[b - dn]) / a[b],
                             d * (c[b] - sma[b]) / a[b], d * pos, vr[b]])
    hour = ((df.index[b] - pd.Timedelta(seconds=1)).hour + (df.index[b] - pd.Timedelta(seconds=1)).minute / 60).to_numpy()
    T = np.column_stack([np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)])
    return np.nan_to_num(X), T


def _ns(idx: pd.DatetimeIndex) -> np.ndarray:
    """UTC nanoseconds, whatever unit pandas stores the index in."""
    return pd.DatetimeIndex(idx).tz_convert("UTC").as_unit("ns").asi8


def orb_trades(data_dir: Path) -> pd.DataFrame:
    rows = []
    for inst in ("NAS100_USD", "SPX500_USD"):
        df = load_candles(inst, "M5", data_dir)
        res = run_backtest(OpeningRangeBreakout(**ORB), _bars(df, inst), get_pair(inst), EQ0, rates=RATES)
        tr = [t for t in res.trades if t.initial_risk]
        if not tr:
            continue
        ent = pd.DatetimeIndex([t.entry_ts for t in tr])
        d = np.array([1 if t.side > 0 else -1 for t in tr])
        bar = df.index.searchsorted(ent, side="left") - 1      # last bar strictly before the fill bar (bars are close-labelled)
        X, T = features(df, bar, d, 5)
        rows.append(pd.DataFrame({"entry": _ns(ent), "exit": _ns(pd.DatetimeIndex([t.exit_ts for t in tr])),
                                  "r": [t.r_multiple for t in tr], "d": d, "inst": inst,
                                  **{f"x{j}": X[:, j] for j in range(X.shape[1])},
                                  **{f"t{j}": T[:, j] for j in range(T.shape[1])}}))
    return pd.concat(rows).sort_values("entry", kind="stable").reset_index(drop=True)


def gold_trades(data_dir: Path) -> pd.DataFrame:
    df = load_candles("XAU_USD", "M15", data_dir)
    book = RS.Book.from_frame(df, 15)
    t = RS.simulate(book, RS.signals(df, **GOLD))
    X, T = features(df, t.sig, t.d, 15)
    return pd.DataFrame({"entry": _ns(book.ts[t.e]), "exit": _ns(book.ts[t.x]), "r": t.r_net, "d": t.d,
                         "inst": "XAU_USD", **{f"x{j}": X[:, j] for j in range(X.shape[1])},
                         **{f"t{j}": T[:, j] for j in range(T.shape[1])}})


def daily(tr: pd.DataFrame, take: np.ndarray, days: pd.DatetimeIndex) -> pd.Series:
    s = pd.Series(tr["r"].to_numpy()[take] * RISK,
                  index=pd.to_datetime(tr["exit"].to_numpy()[take], utc=True).tz_localize(None).normalize())
    return s.groupby(level=0).sum().reindex(days, fill_value=0.0)


def summary(tr, take, scored, days) -> dict:
    r = tr["r"].to_numpy()
    taken, skipped = r[take], r[scored & ~take]
    dly = daily(tr, take, days)
    return {"n": int(take.sum()), "rate": float(take.sum() / max(scored.sum(), 1)),
            "r_taken": float(taken.mean()) if len(taken) else np.nan,
            "r_skipped": float(skipped.mean()) if len(skipped) else np.nan, "sharpe": ann_sharpe(dly), "daily": dly}


def _f(x, d=3):
    return "n/a" if x is None or not np.isfinite(x) else f"{x:+.{d}f}"


def line(name, s):
    return (f"{name}: taken {s['n']} ({s['rate'] * 100:.0f}%), R taken {_f(s['r_taken'])}, R skipped "
            f"{_f(s['r_skipped'])}, Sharpe {_f(s['sharpe'], 2)}")


def run_base(name: str, tr: pd.DataFrame, seeds: int, rng, prog) -> List[str]:
    out = [f"== {name}: {len(tr)} trades, {pd.to_datetime(tr['entry'].iloc[0])} to {pd.to_datetime(tr['exit'].iloc[-1])}"]
    r = tr["r"].to_numpy()
    entry, exit_ = tr["entry"].to_numpy(), tr["exit"].to_numpy()
    Xm = tr[[c for c in tr if c.startswith("x")]].to_numpy()
    Xt = np.column_stack([Xm, tr[[c for c in tr if c.startswith("t")]].to_numpy()])
    t0 = pd.to_datetime(entry[WARMUP], utc=True).tz_localize(None).normalize()
    days = pd.bdate_range(t0, pd.to_datetime(exit_[-1], utc=True).tz_localize(None).normalize())
    sets = [(_label(p), p) for p in param_grid(GRID)]
    fam = Family(f"memory on {name}", name)
    st: Dict[str, dict] = {}
    scores = {}
    scored = None
    for lab, p in sets:
        X = Xm if p["feat"] == "market" else Xt
        key = (p["feat"], p["k"])
        if key not in scores:
            scores[key] = M.knn_scores(X, r, entry, exit_, p["k"], warmup=WARMUP)
        sc = scores[key]
        scored = np.isfinite(sc)
        take = scored & (sc > p["thr"])
        st[lab] = summary(tr, take, scored, days)
        fam.trials[lab] = st[lab]["daily"]
        fam.trades_per_year[lab] = st[lab]["n"] / (len(days) / 252)
        fam.cost_per_year[lab] = 0.0
        prog.advance(1, f"{name}: {lab}")
    analyse(fam)
    res = fam.result
    frozen = res["picks"][-1][2]
    fp = dict(sets)[frozen]
    allt = summary(tr, scored, scored, days)
    fs = st[frozen]
    X = Xm if fp["feat"] == "market" else Xt
    rnd = [summary(tr, M.random_take(scored, fs["rate"], rng), scored, days) for _ in range(seeds)]
    shuf = []
    for _ in range(seeds):
        sc = M.knn_scores(X, r, entry, exit_, fp["k"], warmup=WARMUP, rng=rng)
        shuf.append(summary(tr, np.isfinite(sc) & (sc > fp["thr"]), scored, days))
    rec_sc = M.recent_scores(r, entry, exit_, fp["k"], warmup=WARMUP)
    rec = summary(tr, np.isfinite(rec_sc) & (rec_sc > fp["thr"]), scored, days)
    # same neighbour search on the volatility ratio alone: does "pattern" memory beat a plain vol filter?
    vol_sc = M.knn_scores(tr[["x4"]].to_numpy(), r, entry, exit_, fp["k"], warmup=WARMUP)
    vol = summary(tr, np.isfinite(vol_sc) & (vol_sc > fp["thr"]), scored, days)
    prog.advance(1, f"{name}: baselines")

    def mean(lst):
        return {"n": int(np.mean([x["n"] for x in lst])), "rate": float(np.mean([x["rate"] for x in lst])),
                "r_taken": float(np.nanmean([x["r_taken"] for x in lst])),
                "r_skipped": float(np.nanmean([x["r_skipped"] for x in lst])),
                "sharpe": float(np.nanmean([x["sharpe"] for x in lst]))}
    beat_r = float(np.mean([x["r_taken"] < fs["r_taken"] for x in rnd]))
    beat_s = float(np.mean([x["r_taken"] < fs["r_taken"] for x in shuf]))
    pos = sum(np.nan_to_num(s["r_taken"] - s["r_skipped"]) > 0 for s in st.values())
    out += [f"grid: WF Sharpe {res['wfo_sharpe']:.2f}, DSR {res['dsr']:.2f}, PBO {res['pbo']:.2f}, blend "
            f"{res['blend_sharpe']:.2f}, median {res['median_trial_sharpe']:.2f}, naive {res['naive_sharpe']:.2f}, "
            f"grade {grade(res)}",
            f"variants whose taken trades beat their skipped ones: {pos} of {len(st)}; median gap "
            f"{np.nanmedian([s['r_taken'] - s['r_skipped'] for s in st.values()]):+.3f}R",
            f"frozen: {frozen}",
            "  " + line("All trades (no memory)", allt),
            "  " + line("Memory (frozen)", fs),
            "  " + line(f"Random skips, same rate ({seeds} seeds)", mean(rnd)) + f"; memory beat {beat_r * 100:.0f}%",
            "  " + line(f"Shuffled memory ({seeds} seeds)", mean(shuf)) + f"; memory beat {beat_s * 100:.0f}%",
            "  " + line(f"Last {fp['k']} trades only (no similarity)", rec),
            "  " + line("Volatility-only memory (vol ratio feature alone)", vol),
            "WF picks: " + "; ".join(f"{a:%Y-%m}..{b:%Y-%m} {p}" for a, b, p in res["picks"]),
            "per variant:"]
    out += ["  " + line(lab, s) for lab, s in sorted(st.items(), key=lambda kv: -np.nan_to_num(kv[1]["sharpe"], nan=-9))]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orb-dir", default=str(HERE / "data" / "lse"))
    ap.add_argument("--gold-dir", default=str(HERE / "data" / "oanda"))
    ap.add_argument("--out", default=str(HERE / "reports" / "memory.txt"))
    ap.add_argument("--idea", default="trade-memory")
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    a = ap.parse_args(argv)
    t0 = _time.time()
    rng = np.random.default_rng(5)
    prog = LabProgress(a.idea, 2 * (len(list(param_grid(GRID))) + 1))
    lines: List[str] = []
    for name, fn, d in (("ORB or15 breakout range rr2 (S&P + Nasdaq)", orb_trades, a.orb_dir),
                        ("Gold RSI 70 + rising STD, M15", gold_trades, a.gold_dir)):
        prog.set_stage(f"building trades: {name}")
        try:
            tr = fn(Path(d))
        except SystemExit as exc:
            lines.append(f"== {name}: skipped ({exc})")
            continue
        print(f"{name}: {len(tr)} trades ({_time.time() - t0:.0f}s)", file=sys.stderr)
        lines += run_base(name, tr, a.seeds, rng, prog)
    prog.finish()
    text = "\n".join(lines)
    print(text)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text + "\n", encoding="utf-8")
    print(f"wrote {a.out} in {_time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
