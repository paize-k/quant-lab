#!/usr/bin/env python
"""Does the Donchian trend bot hold up on more instruments? And does it then
trade often enough (10-15 trades a week)?

    python fetch_forex_history.py --pairs GBP_JPY,AUD_JPY,... --granularity H4 --days 3650
    python fetch_macro_data.py          # calendar, COT, rates (as for macro_lab.py)
    python universe_lab.py              # writes reports/universe_trend.html

The live trend bot trades 7 majors on H4 (entry 55, 3 ATR stop) with all four
macro filters. This lab runs the same rules on wider, fixed universes, chosen
*before* looking at results:

* **7 majors**: the live bot's list (the baseline).
* **All FX**: the majors plus every liquid G10 cross we have data for.
* **All FX + gold + indices**: also XAU_USD and the index CFDs (S&P 500,
  Nasdaq 100, Dow, DAX) when their candles are there.

Each universe runs the same 8 settings as strategy_lab/macro_lab (entry 20 or
55, ATR stop 2 or 3, signals on 4H or daily bars), each with no filter, the
carry filter, and all four filters (the live set-up). Then:

* **Portfolio, like the live bot.** Every instrument is backtested on its own
  (one position at a time, the bot's per-pair breakers), then the trades are
  merged in time order through the bot's **currency-exposure cap** (1% net
  risk per currency, 0.5% per trade: at most two same-way bets on one
  currency). A trade the cap would have blocked is dropped. Each trade is
  scaled to exactly the chosen risk of the *starting* balance (no
  compounding), so drawdowns read directly as a prop-firm would see them.
* **Financing from history.** The fixed 2026 swap table is switched off.
  Instead every night held is charged or credited from the policy-rate
  differential at that time (BIS rates, point in time) minus OANDA's 1% FX
  admin fee; index CFDs pay or earn the quote currency's rate -/+ 2.5%;
  gold is treated as a currency with a 0% rate. Wednesday (FX, gold) or
  Friday (indices) books three nights.
* **Overfitting checks** as in strategy_lab.py: anchored walk-forward Sharpe,
  deflated Sharpe and PBO per universe, plus one pooled family where the
  universe and filter are also choices.
* **Correlation** of the instruments' daily returns, and the "effective
  number of independent bets" it implies.
* **Prop-account check**: a 5% trailing max loss and a 3% daily loss at 0.25%
  and 0.5% risk per trade, on 4-hour marked-to-market equity, from a new
  start every week of the history.
"""

from __future__ import annotations

import argparse
import dataclasses
import html
import multiprocessing as mp
import sys
import time as _time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backtest_report import CSS, _bars, _png, load_candles  # noqa: E402
from macro_lab import load_macro  # noqa: E402
from quant_lab.core.wfo import param_grid  # noqa: E402
from quant_lab.forex.config import get_pair  # noqa: E402
from quant_lab.forex.config.pairs import is_index  # noqa: E402
from quant_lab.forex.engine import rollovers_between, run_backtest  # noqa: E402
from quant_lab.forex.macro import MacroFiltered, RateBook  # noqa: E402
from quant_lab.forex.macro.rates import split_pair  # noqa: E402
from quant_lab.forex.momentum import TRADING_DAYS, daily_panel  # noqa: E402
from quant_lab.forex.strategies import DonchianTrend  # noqa: E402
from strategy_lab import EQ0, MAJORS, RATES, Family, _daily, _label, analyse, ann_sharpe, grade  # noqa: E402

HERE = Path(__file__).resolve().parent

CROSSES = ["NZD_USD", "EUR_GBP", "EUR_CHF", "AUD_NZD", "AUD_CAD", "GBP_JPY", "AUD_JPY", "CAD_JPY", "CHF_JPY",
           "NZD_JPY", "GBP_CHF", "EUR_AUD", "GBP_AUD", "EUR_CAD", "GBP_CAD", "EUR_NZD"]
EXTRAS = ["XAU_USD", "SPX500_USD", "NAS100_USD", "US30_USD", "DE30_EUR", "DE40_EUR"]
UNIVERSES = {
    "7 majors (live)": MAJORS,
    "All FX": MAJORS + CROSSES,
    "All FX + gold + indices": MAJORS + CROSSES + EXTRAS,
}
GRID = {"entry_channel": [20, 55], "atr_stop": [2.0, 3.0], "signal_minutes": [240, 1440]}
LIVE = {"entry_channel": 55, "atr_stop": 3.0, "signal_minutes": 240}     # run_forex_bot.BOT_PARAMS
VARIANTS = {"none": "No filter", "carry": "Carry filter", "all": "All four filters (live)"}
BASE_RISK = 0.005            # ForexRiskLimits().risk_per_trade; every trade is rescaled to this
CURRENCY_CAP = 0.01          # ForexRiskLimits().max_currency_exposure
FX_ADMIN, INDEX_ADMIN = 1.0, 2.5   # OANDA financing admin fee, % a year
PROP_TRAIL, PROP_DAILY, PROP_TARGET = 0.05, 0.03, 0.08
LIVE_LABEL = _label(LIVE)


# ------------------------------------------------------------ trades ----
@dataclass
class TradeRec:
    inst: str
    side: int
    entry_ts: pd.Timestamp
    exit_ts: pd.Timestamp
    risk: float                  # initial risk as a fraction of the run's starting equity
    ts: np.ndarray               # 4-hour bar times with P&L for this trade (naive UTC datetime64)
    pnl: np.ndarray              # P&L at those times as a fraction of EQ0, financing included
    financing: float = 0.0       # the financing part of the total, fraction of EQ0


def financing_rate(inst: str, side: int, ts, rates: RateBook) -> float:
    """Yearly financing in % of notional for ``side`` (+ = credit), OANDA style."""
    b, q = split_pair(inst)
    if is_index(inst):
        ref = rates.rate(q, ts)
        if ref is None:
            return -INDEX_ADMIN
        return -(ref + INDEX_ADMIN) if side > 0 else (ref - INDEX_ADMIN)
    rb = 0.0 if b == "XAU" else rates.rate(b, ts)
    rq = rates.rate(q, ts)
    if rb is None or rq is None:
        return -FX_ADMIN
    return side * (rb - rq) - FX_ADMIN


def nights(inst: str, d: date) -> int:
    if d.weekday() >= 5:
        return 0
    triple = 4 if is_index(inst) else 2              # Friday for index CFDs, Wednesday for FX and gold
    return 3 if d.weekday() == triple else 1


def trade_records(inst: str, res, spec, rates: RateBook) -> List[TradeRec]:
    """Split the run's mark-to-market equity changes by trade and add
    point-in-time financing (the engine's swap table is zeroed)."""
    eq = res.equity
    d = eq.diff().fillna(eq.iloc[0] - res.initial_equity)
    t_idx = eq.index
    out = []
    # Each equity change belongs to the last trade entered at or before it
    # (one position at a time). Bar times are bar opens, so the entry bar's
    # own mark-to-market carries the entry bar's timestamp.
    entries = pd.DatetimeIndex([t.entry_ts for t in res.trades])
    owner = entries.searchsorted(t_idx, side="right") - 1
    dv = d.to_numpy()
    for k, t in enumerate(res.trades):
        sel = (owner == k) & (t_idx <= t.exit_ts)     # later bars are flat (no P&L)
        ts = t_idx[sel]
        pnl = dv[sel].copy()
        notional = abs(t.qty) * spec.base_to_account_rate("USD", t.entry_price, RATES)
        prev, fin = pd.Timestamp(t.entry_ts), 0.0
        for k, now in enumerate(ts):
            for day in rollovers_between(prev.to_pydatetime(), now.to_pydatetime()):
                n = nights(inst, day)
                if n:
                    f = notional * financing_rate(inst, t.side, now, rates) / 100 / 365 * n
                    pnl[k] += f
                    fin += f
            prev = now
        out.append(TradeRec(inst, int(t.side), pd.Timestamp(t.entry_ts), pd.Timestamp(t.exit_ts),
                            t.initial_risk / res.initial_equity, ts.tz_convert(None).to_numpy(), pnl / EQ0, fin / EQ0))
    return out


# ------------------------------------------------------------ running ----
_G: dict = {}        # read-only state for worker processes (fork)


def _filters(variant: str) -> list:
    return _G["macro"].filters(variant, 240)


def run_instrument(job: Tuple[str, str]) -> Tuple[str, str, Dict[str, List[TradeRec]], dict]:
    inst, variant = job
    bars = _G["bars"][inst]
    spec = dataclasses.replace(get_pair(inst), swap_long_per_100k=0.0, swap_short_per_100k=0.0)
    out, info = {}, {"seen": 0, "blocked": 0, "years": (bars[-1].ts - bars[0].ts).days / 365.25}
    for params in param_grid(GRID):
        strat = MacroFiltered(DonchianTrend(**params), _filters(variant), pair=inst)
        res = run_backtest(strat, bars, spec, EQ0, rates=RATES)
        out[_label(params)] = trade_records(inst, res, spec, _G["macro"].rates)
        if _label(params) == LIVE_LABEL:
            info["seen"], info["blocked"] = strat.entries_seen, sum(strat.blocked.values())
    return inst, variant, out, info


# ---------------------------------------------------------- portfolio ----
@dataclass
class Book:
    """One portfolio: universe x filter variant x setting."""
    trades: List[TradeRec]
    taken: List[TradeRec]
    blocked_by_cap: int


def through_cap(trades: List[TradeRec], cap: Optional[float] = CURRENCY_CAP) -> Book:
    """Replay entries in time order through the live bot's currency cap.
    Every trade counts as BASE_RISK at entry, as the bot's guard sees it."""
    trades = sorted(trades, key=lambda t: (t.entry_ts, t.inst))
    open_: List[TradeRec] = []
    taken, blocked = [], 0
    for t in trades:
        open_ = [o for o in open_ if o.exit_ts > t.entry_ts]
        if cap is not None:
            expo: Dict[str, float] = {}
            for o in open_:
                b, q = split_pair(o.inst)
                expo[b] = expo.get(b, 0.0) + o.side * BASE_RISK
                expo[q] = expo.get(q, 0.0) - o.side * BASE_RISK
            b, q = split_pair(t.inst)
            ok = True
            for ccy, delta in ((b, t.side * BASE_RISK), (q, -t.side * BASE_RISK)):
                before = expo.get(ccy, 0.0)
                after = before + delta
                if abs(after) > cap + 1e-12 and abs(after) > abs(before):
                    ok = False
            if not ok:
                blocked += 1
                continue
        open_.append(t)
        taken.append(t)
    return Book(trades, taken, blocked)


def h4_pnl(taken: List[TradeRec], risk: float = BASE_RISK) -> pd.Series:
    """P&L per 4-hour bar as a fraction of the starting balance, every trade
    scaled to risk exactly ``risk`` of the starting balance."""
    if not taken:
        return pd.Series(dtype=float)
    ts = np.concatenate([t.ts for t in taken])
    v = np.concatenate([t.pnl * (risk / t.risk if t.risk > 0 else 0.0) for t in taken])
    s = pd.Series(v, index=pd.DatetimeIndex(ts).tz_localize("UTC"))
    return s.groupby(level=0).sum().sort_index()


def daily_returns(pnl: pd.Series, index: pd.DatetimeIndex) -> pd.Series:
    eq = (EQ0 * (1 + pnl.cumsum())).reindex(index.union(pnl.index)).ffill().fillna(EQ0)
    return _daily(eq)


def trades_per_week(taken: List[TradeRec], start, end) -> pd.Series:
    weeks = pd.date_range(pd.Timestamp(start).floor("D"), pd.Timestamp(end), freq="W-SUN", tz="UTC")
    s = pd.Series(1, index=pd.DatetimeIndex([t.entry_ts for t in taken]))
    return s.resample("W-SUN").sum().reindex(weeks, fill_value=0)


# --------------------------------------------------------------- prop ----
def prop_check(pnl: pd.Series, trail: float = PROP_TRAIL, daily: float = PROP_DAILY,
               target: float = PROP_TARGET, horizon_days: int = 365) -> dict:
    """Fixed-size (non-compounding) equity on 4-hour closes. Prop rules:
    equity may not fall ``trail`` below its high-water mark, nor ``daily``
    below the balance at the start of the trading day (17:00 New York).

    Returns full-history figures and, for a fresh account started every week,
    how often it breaks a rule within a year and how often it makes
    ``target`` first."""
    if pnl.empty:
        return {}
    eq = 1 + pnl.cumsum()
    day = (eq.index.tz_convert("America/New_York") + pd.Timedelta(hours=7)).date   # 17:00 NY roll
    day_start = eq.groupby(day).transform("first") - pnl.groupby(day).transform("first")
    worst_day = float((eq / day_start - 1).min())
    dd = eq - eq.cummax()                 # in fractions of the starting balance, as prop firms count it
    starts = pd.date_range(eq.index[0] + pd.Timedelta(days=30), eq.index[-1] - pd.Timedelta(days=horizon_days),
                           freq="7D")
    v, t = eq.to_numpy(), eq.index
    dkey = np.asarray(day)
    breach = passed = 0
    times = []
    for s in starts:
        i0 = t.searchsorted(s)
        i1 = t.searchsorted(s + pd.Timedelta(days=horizon_days))
        base = v[i0 - 1] if i0 > 0 else 1.0
        seg = v[i0:i1] - base
        if seg.size == 0:
            continue
        hwm = np.maximum.accumulate(np.maximum(seg, 0.0))
        trail_hit = np.nonzero(seg <= hwm - trail)[0]
        # daily: compare with the balance at the previous day's last bar
        segd = dkey[i0:i1]
        prev_close = np.concatenate([[0.0], seg[:-1]])
        new_day = np.concatenate([[True], segd[1:] != segd[:-1]])
        day_open = pd.Series(np.where(new_day, prev_close, np.nan)).ffill().to_numpy()
        daily_hit = np.nonzero(seg <= day_open - daily)[0]
        fail = min([x[0] for x in (trail_hit, daily_hit) if x.size], default=None)
        win = np.nonzero(seg >= target)[0]
        win_i = win[0] if win.size else None
        if fail is not None and (win_i is None or fail < win_i):
            breach += 1
            times.append((t[i0 + fail] - t[i0]).days)
        elif win_i is not None:
            passed += 1
    n = max(len(starts), 1)
    return {"max_dd": float(-dd.min()), "worst_day": -worst_day, "p_breach": breach / n, "p_pass": passed / n,
            "median_days_to_breach": float(np.median(times)) if times else float("nan"), "starts": len(starts),
            "ann_return": float(pnl.sum() / ((pnl.index[-1] - pnl.index[0]).days / 365.25))}


def past_winners(daily: pd.DataFrame, entries: Dict[str, pd.DatetimeIndex], warmup_years: int = 2) -> dict:
    """"Just trade the instruments that have worked": at the start of each
    calendar year keep the instruments whose Sharpe so far is above zero and
    trade only those for that year (no look-ahead). Compared with trading all
    of them over the same years. No currency cap here, to keep it simple."""
    years = sorted(set(daily.index.year))[warmup_years:]
    picked, every, n_sel, n_tr, n_all = [], [], [], 0, 0
    for y in years:
        past, now = daily[daily.index.year < y], daily[daily.index.year == y]
        sel = [c for c in daily if ann_sharpe(past[c]) > 0]
        picked.append(now[sel].sum(axis=1))
        every.append(now.sum(axis=1))
        n_sel.append(len(sel))
        n_tr += sum(int((entries[c].year == y).sum()) for c in sel)
        n_all += sum(int((entries[c].year == y).sum()) for c in daily)
    a, b = pd.concat(picked), pd.concat(every)
    weeks = len(a) / TRADING_DAYS * 52.18
    return {"years": f"{years[0]}-{years[-1]}", "avg_selected": float(np.mean(n_sel)), "of": daily.shape[1],
            "sharpe": ann_sharpe(a), "sharpe_all": ann_sharpe(b), "ret": float(a.mean() * TRADING_DAYS),
            "ret_all": float(b.mean() * TRADING_DAYS), "tpw": n_tr / weeks, "tpw_all": n_all / weeks}


# ----------------------------------------------------------- analysis ----
@dataclass
class UniverseResult:
    name: str
    insts: List[str]
    variant: str
    family: Family
    books: Dict[str, Book] = field(default_factory=dict)
    live_pnl: pd.Series = None
    weekly: pd.Series = None
    blocked_share_filters: float = 0.0
    nocap_trades_per_week: float = 0.0


def build(name: str, insts: List[str], variant: str, recs: dict, info: dict, index) -> UniverseResult:
    fam = Family(f"{name} | {VARIANTS[variant]}", "")
    ur = UniverseResult(name, insts, variant, fam)
    years = max(info[(i, variant)]["years"] for i in insts)
    for lab in recs[insts[0], variant]:
        trades = [t for i in insts for t in recs[i, variant][lab]]
        book = through_cap(trades)
        ur.books[lab] = book
        pnl = h4_pnl(book.taken)
        fam.trials[lab] = daily_returns(pnl, index)
        fam.trades_per_year[lab] = len(book.taken) / years
        fam.cost_per_year[lab] = 0.0
        if lab == LIVE_LABEL:
            ur.live_pnl = pnl
            ur.weekly = trades_per_week(book.taken, index[0], index[-1])
            ur.nocap_trades_per_week = len(trades) / years / 52.18
    seen = sum(info[(i, variant)]["seen"] for i in insts)
    ur.blocked_share_filters = sum(info[(i, variant)]["blocked"] for i in insts) / seen if seen else 0.0
    analyse(fam)
    return ur


def correlations(recs: dict, insts: List[str], index) -> pd.DataFrame:
    cols = {}
    for i in insts:
        pnl = h4_pnl(recs[i, "all"][LIVE_LABEL])
        if not pnl.empty:
            cols[i] = daily_returns(pnl, index)
    return pd.DataFrame(cols).fillna(0.0).corr()


def n_eff(corr: pd.DataFrame) -> Tuple[float, float]:
    n = len(corr)
    if n < 2:
        return float("nan"), float(n)
    rho = float((corr.to_numpy().sum() - n) / (n * (n - 1)))
    return rho, n / (1 + (n - 1) * max(rho, 0.0))


# -------------------------------------------------------------- report ----
def _pct(x, d=1):
    return "—" if x is None or not np.isfinite(x) else f"{x * 100:.{d}f}%"


def write(results: List[UniverseResult], pooled: Family, recs: dict, corr: pd.DataFrame, per_inst: pd.DataFrame,
          props: Dict[Tuple[str, float], dict], winners: dict, missing: List[str], data_note: str,
          path: Path) -> None:
    rows = ""
    for ur in results:
        r = ur.family.result
        lp = ur.live_pnl if ur.live_pnl is not None else pd.Series(dtype=float)
        live_sh = ann_sharpe(ur.family.trials[LIVE_LABEL])
        eq = lp.cumsum()
        dd = float((eq.cummax() - eq).max()) if len(eq) else float("nan")
        yrs = r["years"]
        live_ret = float(lp.sum() / yrs) if len(lp) else float("nan")
        wk = ur.weekly
        rows += (f"<tr><th>{html.escape(ur.name)}</th><td>{html.escape(VARIANTS[ur.variant])}</td>"
                 f"<td>{len(ur.insts)}</td><td><b>{wk.mean():.1f}</b></td><td>{ur.nocap_trades_per_week:.1f}</td>"
                 f"<td>{(wk >= 10).mean():.0%}</td><td>{live_sh:.2f}</td><td>{_pct(live_ret)}</td><td>{_pct(dd)}</td>"
                 f"<td><b>{grade(r)}</b></td><td>{r['wfo_sharpe']:.2f}</td><td>{r['median_trial_sharpe']:.2f}</td>"
                 f"<td>{r['dsr']:.2f}</td><td>{r['pbo']:.2f}</td><td>{_pct(ur.blocked_share_filters, 0)}</td></tr>")
    table = ("<table><thead><tr><th>Universe</th><th>Filters</th><th>Instruments</th>"
             "<th>Trades / week (live settings)</th><th>Trades / week before the currency cap</th>"
             "<th>Weeks with 10+ trades</th><th>Sharpe (live settings)</th><th>Return / yr at 0.5% risk</th>"
             "<th>Max drawdown at 0.5% risk</th><th>Grade</th><th>Walk-forward Sharpe</th>"
             "<th>Median setting Sharpe</th><th>Deflated Sharpe</th><th>PBO</th><th>Signals blocked by filters</th>"
             f"</tr></thead><tbody>{rows}</tbody></table>")

    labs = list(results[0].family.trials)
    head = "".join(f"<th>{html.escape(u.name)}<br>{html.escape(VARIANTS[u.variant])}</th>" for u in results)
    body = ""
    for lab in labs:
        cells = "".join(f"<td>{u.family.trades_per_year[lab] / 52.18:.1f} / {ann_sharpe(u.family.trials[lab]):+.2f}</td>"
                        for u in results)
        body += f"<tr><th>{html.escape(lab)}{' (live)' if lab == LIVE_LABEL else ''}</th>{cells}</tr>"
    setting_table = (f"<table><thead><tr><th>Setting (trades / week, Sharpe)</th>{head}</tr></thead>"
                     f"<tbody>{body}</tbody></table>")

    # live-settings equity per universe, all four filters
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for ur in results:
        if ur.variant == "all" and ur.live_pnl is not None and len(ur.live_pnl):
            eq = ur.live_pnl.cumsum() * 100
            ax.plot(eq.index, eq.values, lw=1.3, label=ur.name)
    ax.axhline(0, color="grey", lw=0.6)
    ax.set_ylabel("Cumulative % of starting balance"), ax.grid(alpha=0.3), ax.legend(fontsize=8)
    ax.set_title("Live settings (55 / 3 ATR / 4H) with all four filters, 0.5% risk per trade, no compounding")
    eq_png = _png(fig)

    # weekly trade counts
    fig, ax = plt.subplots(figsize=(10, 3.2))
    bins = np.arange(0, 31) - 0.5
    for ur in results:
        if ur.variant == "all":
            ax.hist(ur.weekly.clip(upper=29), bins=bins, alpha=0.55, label=f"{ur.name} (mean {ur.weekly.mean():.1f})")
    ax.axvspan(9.5, 15.5, color="green", alpha=0.08, label="10-15 a week")
    ax.set_xlabel("New trades in a week"), ax.set_ylabel("Weeks"), ax.legend(fontsize=8), ax.grid(alpha=0.3)
    wk_png = _png(fig)

    # correlation heatmap
    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    im = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.set_xticks(range(len(corr))), ax.set_xticklabels(corr.columns, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr))), ax.set_yticklabels(corr.index, fontsize=7)
    fig.colorbar(im, ax=ax, shrink=0.7)
    ax.set_title("Correlation of daily strategy returns (live settings, all four filters)")
    corr_png = _png(fig)

    neff_rows = ""
    for name, insts in UNIVERSES.items():
        sub = [i for i in insts if i in corr.index]
        rho, ne = n_eff(corr.loc[sub, sub])
        neff_rows += f"<tr><th>{html.escape(name)}</th><td>{len(sub)}</td><td>{rho:.2f}</td><td>{ne:.1f}</td></tr>"

    prop_rows = ""
    for (uname, risk), p in props.items():
        if not p:
            continue
        prop_rows += (f"<tr><th>{html.escape(uname)}</th><td>{risk * 100:.2f}%</td><td>{_pct(p['ann_return'])}</td>"
                      f"<td>{_pct(p['max_dd'])}</td><td>{_pct(p['worst_day'])}</td><td><b>{p['p_breach']:.0%}</b></td>"
                      f"<td>{p['p_pass']:.0%}</td><td>{p['median_days_to_breach']:.0f}</td></tr>")

    inst_rows = "".join(
        f"<tr><th>{i}</th><td>{r.trades_yr:.1f}</td><td>{r.win:.0%}</td><td>{r.avg_r:+.2f}</td><td>{r.sharpe:.2f}</td>"
        f"<td>{r.fin_r:+.2f}</td></tr>" for i, r in per_inst.iterrows())

    pr = pooled.result
    base = next(u for u in results if u.name.startswith("7") and u.variant == "all")
    wide = [u for u in results if u.variant == "all"][-1]
    verdict = (
        f"With the live settings and all four filters, the 7 majors make <b>{base.weekly.mean():.1f} trades a week</b>; "
        f"{html.escape(wide.name)} ({len(wide.insts)} instruments) makes <b>{wide.weekly.mean():.1f}</b> after the "
        f"currency cap ({wide.nocap_trades_per_week:.1f} before it). "
        f"Sharpe at the live settings: {ann_sharpe(base.family.trials[LIVE_LABEL]):.2f} vs "
        f"{ann_sharpe(wide.family.trials[LIVE_LABEL]):.2f}. Walk-forward Sharpe {base.family.result['wfo_sharpe']:.2f} vs "
        f"{wide.family.result['wfo_sharpe']:.2f}, deflated Sharpe {base.family.result['dsr']:.2f} vs "
        f"{wide.family.result['dsr']:.2f}, PBO {base.family.result['pbo']:.2f} vs {wide.family.result['pbo']:.2f}. "
        f"Letting walk-forward pick universe, filter and setting together: Sharpe {pr['wfo_sharpe']:.2f}, deflated "
        f"Sharpe {pr['dsr']:.2f}, PBO {pr['pbo']:.2f} ({pr['trials']} combinations), graded <b>{grade(pr)}</b>.")

    miss = (f"<p class=mut>No data for: {', '.join(missing)} (not downloaded or not offered on the account), so "
            f"they are left out of every universe.</p>" if missing else "")
    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content='width=device-width,initial-scale=1'><title>Wider trend universe</title>
<style>{CSS}</style></head><body><main>
<h1>Trend bot on more instruments</h1>
<p class=mut>Generated {date.today():%d %b %Y}. OANDA H4 bid/ask candles. {html.escape(data_note)}</p>
{miss}
<div class='card verdict'>{verdict}</div>
<h2>Universes compared</h2>
<p>Each row is a portfolio: every instrument backtested with the same rules, then merged through the live bot's
currency cap (1% net risk per currency, 0.5% per trade). <b>Trades / week</b>, <b>Sharpe</b>, <b>return</b> and
<b>drawdown</b> are for the live settings (entry 55, 3 ATR stop, 4H). <b>Walk-forward</b>, <b>deflated Sharpe</b> and
<b>PBO</b> use all 8 settings, as in the strategy comparison report: walk-forward picks a setting on the past and
scores it on the next unseen year, deflated Sharpe is the chance the best setting's Sharpe is real after counting how
many were tried (above 0.9 is convincing), and PBO is how often the in-sample winner lands in the bottom half out of
sample (below 0.3 is good, 0.5 is a coin flip).</p>
{table}
<img alt='equity by universe' src='{eq_png}'>
<h2>Every setting</h2>
<p>All 8 settings, so you can see what a shorter channel or a tighter stop does to the trade count. Trades per week
are after the currency cap; Sharpe uses 10 years of daily returns. These are full-period numbers, flattered by
hindsight when you pick the best one; the walk-forward column above is the honest version.</p>
{setting_table}
<h2>How many trades a week?</h2>
<p>New trades opened per calendar week with the live settings and all four filters. The green band is the
10-15 a week you asked about.</p>
<img alt='weekly trade counts' src='{wk_png}'>
<h2>Are the extra instruments really extra bets?</h2>
<p>Crosses share currencies with the majors (GBP/JPY is GBP/USD times USD/JPY), so their trend signals often fire
together. The <b>effective number of independent bets</b> is N / (1 + (N - 1) × average correlation): it says how many
uncorrelated instruments the universe is worth. Diversification improves Sharpe roughly with its square root.</p>
<table><thead><tr><th>Universe</th><th>Instruments</th><th>Average pairwise correlation</th>
<th>Effective independent bets</th></tr></thead><tbody>{neff_rows}</tbody></table>
<img alt='correlation heatmap' src='{corr_png}'>
<h2>Prop-account check</h2>
<p>A 5% trailing max loss (equity may not fall 5% below its peak) and a 3% daily loss (from the balance at 17:00
New York), on equity marked to market every 4 hours, live settings, all four filters. A new account is started every
week of the history and followed for a year. <b>Breach within a year</b> is the share of those starts that broke a
rule; <b>made +8% first</b> is the share that reached +8% before breaking one (a typical challenge target).</p>
<table><thead><tr><th>Universe</th><th>Risk per trade</th><th>Return / yr</th><th>Max drawdown</th><th>Worst day</th>
<th>Breach within a year</th><th>Made +8% first</th><th>Median days to breach</th></tr></thead>
<tbody>{prop_rows}</tbody></table>
<h2>Per instrument</h2>
<p>Live settings, all four filters, each instrument on its own (before the cap). R is profit in units of the risk
taken; financing R is the part of it that came from overnight financing.</p>
<table><thead><tr><th>Instrument</th><th>Trades / yr</th><th>Win rate</th><th>Average R</th><th>Sharpe</th>
<th>Financing R / trade</th></tr></thead><tbody>{inst_rows}</tbody></table>
<h2>Why not just trade the instruments that worked?</h2>
<p>The per-instrument table invites picking the winners (gold, the yen pairs, EUR/USD). That is hindsight. The honest
version is to pick only with the information you had at the time: at the start of each year keep the instruments whose
Sharpe <i>so far</i> is positive, and trade just those that year (live settings, all four filters, no currency cap).</p>
<table><thead><tr><th>Years traded</th><th>Instruments kept (average)</th><th>Sharpe, kept ones</th>
<th>Sharpe, all of them</th><th>Return / yr at 0.5% risk, kept</th><th>Return / yr, all</th>
<th>Trades / week, kept</th><th>Trades / week, all</th></tr></thead><tbody>
<tr><td>{winners['years']}</td><td>{winners['avg_selected']:.1f} of {winners['of']}</td><td><b>{winners['sharpe']:.2f}</b></td>
<td>{winners['sharpe_all']:.2f}</td><td>{_pct(winners['ret'])}</td><td>{_pct(winners['ret_all'])}</td>
<td>{winners['tpw']:.1f}</td><td>{winners['tpw_all']:.1f}</td></tr></tbody></table>
<p>If last year's winners kept winning, the "kept" column would beat "all" clearly and stay positive.</p>
<h2>Caveats</h2>
<ul>
<li>Trades the currency cap blocks are dropped. The live bot would stay flat and could enter that instrument later,
so the capped trade count is a slight underestimate.</li>
<li>Drawdowns use 4-hour closes. Prop firms check equity tick by tick, so real intraday dips are deeper than shown,
especially at 0.5% risk with several trades open.</li>
<li>P&amp;L in other currencies is converted at fixed rates (as in strategy_lab.py). That scales a trade's money but not
its R.</li>
<li>Financing uses central-bank policy rates, not the tom-next rates OANDA actually blends, and ignores index
dividends (a short index CFD pays them, a long earns them). The direction and size are right; exact amounts will
differ.</li>
<li>The macro calendar only has US events, so euro, sterling and yen crosses are never blocked for news.</li>
</ul>
</main></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(page, encoding="utf-8")


# ---------------------------------------------------------------- main ----
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default=str(HERE / "data" / "oanda"))
    ap.add_argument("--macro-dir", default=str(HERE / "data" / "macro"))
    ap.add_argument("--out", default=str(HERE / "reports" / "universe_trend.html"))
    ap.add_argument("--workers", type=int, default=max(1, (mp.cpu_count() or 2) - 0))
    a = ap.parse_args(argv)
    d = Path(a.data_dir)

    frames, missing = {}, []
    for inst in dict.fromkeys(sum(UNIVERSES.values(), [])):
        try:
            frames[inst] = load_candles(inst, "H4", d)
        except SystemExit:
            missing.append(inst)
    if "DE40_EUR" in frames and "DE30_EUR" in frames:
        del frames["DE40_EUR"]                       # the same index under its new name: keep one
    missing = [m for m in missing if not (m == "DE40_EUR" and "DE30_EUR" in frames)
               and not (m == "DE30_EUR" and "DE40_EUR" in frames)]
    if not all(m in frames for m in MAJORS):
        raise SystemExit("need H4 candles for the 7 majors")
    panel = daily_panel({p: frames[p] for p in MAJORS})
    _G["macro"] = load_macro(Path(a.macro_dir), panel)
    _G["bars"] = {i: _bars(df, i) for i, df in frames.items()}
    insts = list(frames)
    universes = {n: [i for i in u if i in frames] for n, u in UNIVERSES.items()}
    first = min(df.index[0] for df in frames.values())
    last = max(df.index[-1] for df in frames.values())
    data_note = (f"{len(insts)} instruments, {first:%b %Y} to {last:%b %Y}. Universes: "
                 + "; ".join(f"{n} = {len(u)}" for n, u in universes.items()) + ".")

    jobs = [(i, v) for i in insts for v in VARIANTS]
    t0 = _time.time()
    recs, info = {}, {}
    ctx = mp.get_context("fork")
    with ctx.Pool(a.workers) as pool:
        for k, (inst, v, out, inf) in enumerate(pool.imap_unordered(run_instrument, jobs), 1):
            recs[inst, v], info[inst, v] = out, inf
            print(f"  [{k}/{len(jobs)}] {inst} {v}: {len(out[LIVE_LABEL])} trades at live settings "
                  f"({_time.time() - t0:.0f}s)", file=sys.stderr)

    index = pd.DatetimeIndex(sorted(set().union(*[df.index for df in frames.values()])))
    results = [build(n, u, v, recs, info, index) for n, u in universes.items() for v in VARIANTS]
    pooled = Family("Universe, filter and setting chosen by walk-forward", "")
    for ur in results:
        for lab, s in ur.family.trials.items():
            key = f"[{ur.name} | {ur.variant}] {lab}"
            pooled.trials[key] = s
            pooled.trades_per_year[key] = ur.family.trades_per_year[lab]
            pooled.cost_per_year[key] = 0.0
    analyse(pooled)

    corr = correlations(recs, insts, index)
    per = {}
    for i in insts:
        tr = recs[i, "all"][LIVE_LABEL]
        yrs = info[i, "all"]["years"]
        rr = np.array([t.pnl.sum() / t.risk for t in tr if t.risk > 0])
        pnl = h4_pnl(tr)
        per[i] = {"trades_yr": len(tr) / yrs, "win": float((rr > 0).mean()) if rr.size else float("nan"),
                  "avg_r": float(rr.mean()) if rr.size else float("nan"),
                  "sharpe": ann_sharpe(daily_returns(pnl, index)) if len(pnl) else float("nan"),
                  "fin_r": float(np.mean([t.financing / t.risk for t in tr if t.risk > 0])) if tr else float("nan")}
    per_inst = pd.DataFrame(per).T.sort_values("sharpe", ascending=False)
    daily = pd.DataFrame({i: daily_returns(h4_pnl(recs[i, "all"][LIVE_LABEL]), index) for i in insts}).fillna(0.0)
    entries = {i: pd.DatetimeIndex([t.entry_ts for t in recs[i, "all"][LIVE_LABEL]]) for i in insts}
    winners = past_winners(daily, entries)
    print(f"past winners: {winners}", file=sys.stderr)

    props = {}
    for ur in results:
        if ur.variant != "all":
            continue
        for risk in (0.0025, 0.005):
            props[ur.name, risk] = prop_check(h4_pnl(ur.books[LIVE_LABEL].taken, risk))
    for ur in results:
        r = ur.family.result
        print(f"{ur.name} | {ur.variant}: {ur.weekly.mean():.1f} trades/wk (cap) {ur.nocap_trades_per_week:.1f} "
              f"(no cap); live Sharpe {ann_sharpe(ur.family.trials[LIVE_LABEL]):.2f}; WF {r['wfo_sharpe']:.2f} "
              f"DSR {r['dsr']:.2f} PBO {r['pbo']:.2f}", file=sys.stderr)
    for k, p in props.items():
        print(f"prop {k}: {p}", file=sys.stderr)
    write(results, pooled, recs, corr, per_inst, props, winners, missing, data_note, Path(a.out))
    print(f"report: {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
