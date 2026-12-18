#!/usr/bin/env python
"""Does the "Powell model" (leaked Powell notes, ronin_ce TikTok) have an
edge on index CFDs?

    python powell_lab.py --idea powell-model     # writes reports/powell.txt

Rules: quant_lab/forex/powell.py. London sweeps and rejects the previous
day's or Asia's high/low -> New York bias the other way; enter on a New York
sweep + CISD (rejection block), stop 5-10 NQ points or at the swing, trail
the stop to new swings or aim for the draw on liquidity.

1. **Discovery set**: Nasdaq 100 + S&P 500 CFDs, 5-minute bid/ask candles,
   8 years. 24 settings: stop at the swing / 0.03% / 0.06% of price (about
   5 and 10 NQ points) x exit trail / DOL target / DOL + trail / 2R x
   premium-discount filter off/on. Walk-forward, deflated Sharpe, PBO.
2. **Baselines** for the setting walk-forward picks last: no London bias
   (any CISD either way), against the bias, the bias direction at a random
   New York bar (30 seeds), random direction at the same entries (30 seeds),
   longs only; plus the SMT filter (NQ vs ES) added on top.
3. **Untouched instruments**: every setting on the Dow, the DAX and gold.

Risk 0.5% of equity per trade per instrument. Costs are the bid/ask spread.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest_report import load_candles  # noqa: E402
from quant_lab.forex import powell as P  # noqa: E402
from quant_lab.research.lab_progress import LabProgress  # noqa: E402
from strategy_lab import Family, analyse, ann_sharpe, grade  # noqa: E402

HERE = Path(__file__).resolve().parent
RISK = 0.005
DISCOVERY = ["NAS100_USD", "SPX500_USD"]
PARTNER = {"NAS100_USD": "SPX500_USD", "SPX500_USD": "NAS100_USD"}
HOLDOUTS = ["US30_USD", "DE30_EUR", "XAU_USD"]
N_SEEDS = 30


def settings() -> List[tuple]:
    out = []
    for stop in ("swing", 0.0003, 0.0006):
        for ex in ("trail", "dol", "dol_trail", "rr2"):
            for pda in (False, True):
                sl = "swing" if stop == "swing" else f"{stop * 100:.2f}%"
                out.append((f"stop {sl}, exit {ex}, premium/discount {'on' if pda else 'off'}",
                            {"stop": stop, "exit": ex, "pda": pda}))
    return out


def run(df: pd.DataFrame, p: dict, bias: str = "london", partner=None, flip=None, rng=None) -> pd.DataFrame:
    st = P.setups(df, stop=p["stop"], pda=p["pda"], bias=bias, partner=partner,
                  rng=rng if bias == "random_time" else None)
    if flip == "coin":
        flip = rng.choice([-1, 1], size=len(st))
    elif flip == "long":
        flip = st["side"].to_numpy()
    return P.simulate(df, st, exit=p["exit"], flip=flip)


def daily(trades: Dict[str, pd.DataFrame], cal: pd.DatetimeIndex, col: str = "r_net") -> pd.Series:
    parts = []
    for t in trades.values():
        idx = pd.DatetimeIndex(t.index).tz_convert(P.NY).tz_localize(None).normalize()
        parts.append(pd.Series(t[col].to_numpy() * RISK, index=idx))
    s = pd.concat(parts) if parts else pd.Series(dtype=float)
    return s.groupby(level=0).sum().reindex(cal, fill_value=0.0)


def stats(trades: Dict[str, pd.DataFrame], cal: pd.DatetimeIndex) -> dict:
    r = pd.concat([t["r_net"] for t in trades.values()]) if trades else pd.Series(dtype=float)
    m = pd.concat([t["r_mid"] for t in trades.values()]) if trades else pd.Series(dtype=float)
    yrs = len(cal) / 261
    n = len(r)
    sd = r.std(ddof=1) if n > 1 else np.nan
    return {"n": n, "per_yr": n / yrs, "r_net": r.mean() if n else np.nan, "r_mid": m.mean() if n else np.nan,
            "win": (r > 0).mean() if n else np.nan, "t": r.mean() / sd * np.sqrt(n) if n > 1 and sd > 0 else np.nan,
            "sharpe": ann_sharpe(daily(trades, cal))}


def fmt(name: str, s: dict) -> str:
    return (f"{name}: {s['n']} trades ({s['per_yr']:.0f}/yr), R mid {s['r_mid']:+.3f}, R net {s['r_net']:+.3f}, "
            f"win {s['win'] * 100:.0f}%, t {s['t']:+.2f}, Sharpe {s['sharpe']:+.2f}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(HERE / "data" / "oanda"))
    ap.add_argument("--out", default=str(HERE / "reports" / "powell.txt"))
    ap.add_argument("--idea", default="powell-model")
    ap.add_argument("--seeds", type=int, default=N_SEEDS)
    a = ap.parse_args(argv)
    data_dir = Path(a.data_dir)
    sets = settings()
    have = {i: load_candles(i, "M5", data_dir) for i in DISCOVERY + HOLDOUTS if (data_dir / f"{i}_M5.csv").exists()}
    disc = {i: have[i] for i in DISCOVERY if i in have}
    if not disc:
        raise SystemExit("no discovery data")
    hold = [i for i in HOLDOUTS if i in have]
    prog = LabProgress(a.idea, len(sets) * (len(disc) + len(hold)) + len(disc) * (2 * a.seeds + 5))

    def cal_of(dfs):
        lo = min(d.index[0] for d in dfs.values()).tz_convert(P.NY).tz_localize(None).normalize()
        hi = max(d.index[-1] for d in dfs.values()).tz_convert(P.NY).tz_localize(None).normalize()
        return pd.bdate_range(lo, hi)

    cal = cal_of(disc)
    out = [f"== Powell model on {', '.join(disc)} M5, {cal[0]:%Y-%m-%d} to {cal[-1]:%Y-%m-%d}"]
    fam = Family("powell model", "Powell notes grid")
    st, trades_by = {}, {}
    for lab, p in sets:
        tr = {i: run(df, p) for i, df in disc.items()}
        prog.advance(len(disc), lab)
        trades_by[lab] = tr
        st[lab] = stats(tr, cal)
        fam.trials[lab] = daily(tr, cal)
        fam.trades_per_year[lab] = st[lab]["per_yr"]
        fam.cost_per_year[lab] = 0.0
    analyse(fam)
    r = fam.result
    frozen = r["picks"][-1][2]
    p = dict(sets)[frozen]
    pos_net = sum(np.nan_to_num(s["r_net"]) > 0 for s in st.values())
    pos_mid = sum(np.nan_to_num(s["r_mid"]) > 0 for s in st.values())
    out += [f"discovery: WF Sharpe {r['wfo_sharpe']:.2f}, DSR {r['dsr']:.2f}, PBO {r['pbo']:.2f}, "
            f"blend {r['blend_sharpe']:.2f}, median {r['median_trial_sharpe']:.2f}, naive {r['naive_sharpe']:.2f}, "
            f"grade {grade(r)}",
            f"settings with R net > 0: {pos_net} of {len(st)} (at mid: {pos_mid})",
            "frozen: " + fmt(frozen, st[frozen])]
    yr = {}
    for t in trades_by[frozen].values():
        for y, v in t["r_net"].groupby(t.index.year).sum().items():
            yr[y] = yr.get(y, 0.0) + v
    out.append("frozen by year (R): " + ", ".join(f"{y} {v:+.1f}" for y, v in sorted(yr.items())))
    eq = (1 + fam.trials[frozen]).cumprod()
    out.append(f"frozen max drawdown {(1 - eq / eq.cummax()).max() * 100:.0f}%")

    # baselines
    real = st[frozen]
    nob = stats({i: run(df, p, bias="none") for i, df in disc.items()}, cal)
    fade = stats({i: run(df, p, bias="fade") for i, df in disc.items()}, cal)
    long_ = stats({i: run(df, p, flip="long") for i, df in disc.items()}, cal)
    smt = stats({i: run(df, p, partner=have.get(PARTNER[i])) for i, df in disc.items() if PARTNER[i] in have}, cal)
    prog.advance(4 * len(disc), "no bias / fade / long / SMT")
    rng = np.random.default_rng(7)
    rt, coin = [], []
    for k in range(a.seeds):
        rt.append(stats({i: run(df, p, bias="random_time", rng=rng) for i, df in disc.items()}, cal))
        coin.append(stats({i: run(df, p, flip="coin", rng=rng) for i, df in disc.items()}, cal))
        prog.advance(2 * len(disc), f"random {k}")

    def vs(name, xs):
        return (f"{name} ({a.seeds} seeds): mean Sharpe {np.mean([c['sharpe'] for c in xs]):+.2f}, "
                f"R mid {np.nanmean([c['r_mid'] for c in xs]):+.3f}, R net {np.nanmean([c['r_net'] for c in xs]):+.3f}, "
                f"real beats {np.mean([c['sharpe'] < real['sharpe'] for c in xs]) * 100:.0f}%")

    out += ["", "-- baselines for the frozen setting",
            fmt("no London bias (any CISD either way)", nob),
            fmt("against the London bias", fade),
            vs("bias direction at a random NY bar", rt),
            vs("random direction at the same entries", coin),
            fmt("longs only (same entries)", long_),
            fmt("with the SMT filter added", smt)]
    prog.advance(len(disc), "baselines")

    # holdouts
    out.append("")
    for i in HOLDOUTS:
        if i not in have:
            out.append(f"{i}: no data, skipped")
            continue
        hc = cal_of({i: have[i]})
        hs = {}
        for lab, q in sets:
            hs[lab] = stats({i: run(have[i], q)}, hc)
            prog.advance(1, f"{i} {lab}")
        npos = sum(np.nan_to_num(x["r_net"]) > 0 for x in hs.values())
        out.append(fmt(f"{i} frozen", hs[frozen]) + f"; {npos}/{len(hs)} settings R net > 0, "
                   f"mean R mid {np.nanmean([x['r_mid'] for x in hs.values()]):+.3f}")
    prog.finish()

    out += ["", "-- every setting (discovery): Sharpe, R mid, R net, trades/yr"]
    for lab in sorted(st, key=lambda k: -np.nan_to_num(st[k]["sharpe"], nan=-9)):
        s = st[lab]
        out.append(f"  {lab}: {s['sharpe']:+.2f} {s['r_mid']:+.3f} {s['r_net']:+.3f} {s['per_yr']:.0f}")
    text = "\n".join(out)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
