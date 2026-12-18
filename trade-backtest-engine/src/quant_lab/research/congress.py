"""Copy-trading US Congress members' disclosed stock trades.

The idea (Alex Carter TikTok, "Claude becomes an AI trader", Dec 2026): an AI
agent watches a politician's disclosed trades through the day and copies them
on a paper account. Members of Congress must report trades within 45 days
(STOCK Act, 2012), so a copier can only act on the *filing* date, not the
trade date.

Rules tested here, per disclosed stock trade:

    signal day   = filing date (reports can appear after the close)
    entry        = next trading day's open, strictly after the filing date
    exit         = close ``hold`` trading days after entry (or the last
                   price available, marked partial)
    excess       = side x (stock return - SPY return over the same window)
                   - cost,  side = +1 for purchases, -1 for sales

``side_mode`` "buys" uses purchases only; "both" also shorts (relative to SPY)
what members sold. Filters: minimum reported amount, maximum filing delay,
and "follow the best": only copy members whose earlier copied trades (closed
before this filing) averaged a positive excess, with at least ``min_past``
of them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

BUY = "purchase"


def clean_trades(raw: pd.DataFrame) -> pd.DataFrame:
    """Stock purchases and sales with a ticker, one row per distinct record."""
    t = raw.drop_duplicates().copy()
    tt = t["transaction_type"].astype(str).str.lower()
    t = t[(t["security_type"].astype(str).str.lower() == "stock") & t["ticker"].notna()
          & (tt.str.startswith("purchase") | tt.str.startswith("sale"))].copy()
    t["side"] = np.where(t["transaction_type"].str.lower().str.startswith(BUY), 1, -1)
    t["transaction_date"] = pd.to_datetime(t["transaction_date"], errors="coerce")
    t["filing_date"] = pd.to_datetime(t["filing_date"], errors="coerce")
    t = t[t["filing_date"].notna() & t["transaction_date"].notna() & (t["transaction_date"] <= t["filing_date"])]
    t["ticker"] = t["ticker"].astype(str).str.strip().str.upper()
    t["delay"] = (t["filing_date"] - t["transaction_date"]).dt.days
    return t.sort_values(["filing_date", "filer_name", "ticker"], kind="stable").reset_index(drop=True)


@dataclass
class Prices:
    opens: pd.DataFrame          # date x ticker
    closes: pd.DataFrame

    @classmethod
    def from_long(cls, df: pd.DataFrame) -> "Prices":
        df = df.copy()
        d = pd.to_datetime(df["date"], utc=True, format="mixed")
        df["date"] = d.dt.tz_localize(None).dt.normalize()
        o = df.pivot_table(index="date", columns="ticker", values="open", aggfunc="last").sort_index()
        c = df.pivot_table(index="date", columns="ticker", values="close", aggfunc="last").sort_index()
        return cls(o, c)


def events(tr: pd.DataFrame, px: Prices, hold: int, cost: float = 0.001, bench: str = "SPY",
           from_trade_date: bool = False) -> pd.DataFrame:
    """One row per trade: entry/exit dates, raw and excess return (side-signed, after cost).

    ``from_trade_date`` enters the day after the member's own trade instead of
    the filing: what the member earned, which a copier can't get.
    """
    days = px.closes.index
    out = []
    for r in tr.itertuples(index=False):
        tk = r.ticker
        if tk not in px.closes.columns:
            continue
        sig = r.transaction_date if from_trade_date else r.filing_date
        e = days.searchsorted(sig, side="right")            # first trading day after the signal day
        if e >= len(days):
            continue
        x = min(e + hold - 1, len(days) - 1)
        po, pc = px.opens[tk].iat[e], px.closes[tk].iat[x]
        bo, bc = px.opens[bench].iat[e], px.closes[bench].iat[x]
        if not (np.isfinite(po) and np.isfinite(pc) and np.isfinite(bo) and np.isfinite(bc)) or po <= 0 or bo <= 0:
            continue
        ret, bret = pc / po - 1, bc / bo - 1
        out.append({"filing_date": r.filing_date, "filer": r.filer_name, "ticker": tk, "side": r.side,
                    "amount": getattr(r, "amount_min_usd", np.nan), "delay": r.delay,
                    "entry": days[e], "exit": days[x], "partial": x < e + hold - 1,
                    "ret": r.side * ret - cost, "excess": r.side * (ret - bret) - cost})
    return pd.DataFrame(out)


def follow_best(ev: pd.DataFrame, min_past: int = 5) -> np.ndarray:
    """True where the member's earlier copied trades, already closed before
    this filing date, number >= min_past and averaged a positive excess."""
    ok = np.zeros(len(ev), bool)
    for filer, g in ev.groupby("filer"):
        for i in g.index:
            past = g[(g["exit"] < ev.at[i, "filing_date"])]
            ok[i] = len(past) >= min_past and past["excess"].mean() > 0
    return ok


def daily_excess(ev: pd.DataFrame, px: Prices, take: np.ndarray, bench: str = "SPY",
                 cost: float = 0.001) -> pd.Series:
    """Equal-weight daily excess return of all open copied positions.

    Each position earns side x (stock daily return - SPY daily return) from
    entry open to exit close; the round-trip cost is charged on the entry day.
    """
    days = px.closes.index
    num = np.zeros(len(days))
    cnt = np.zeros(len(days))
    R = (px.closes / px.closes.shift(1) - 1).to_numpy()            # close-to-close
    R0 = (px.closes / px.opens - 1).to_numpy()                       # entry day: open to close
    col = {t: j for j, t in enumerate(px.closes.columns)}
    b = col[bench]
    for r in ev[take].itertuples(index=False):
        j = col[r.ticker]
        i0, i1 = days.get_loc(r.entry), days.get_loc(r.exit)
        sr = R[i0:i1 + 1, j].copy()
        br = R[i0:i1 + 1, b].copy()
        sr[0], br[0] = R0[i0, j], R0[i0, b]
        x = np.nan_to_num(r.side * (sr - br))
        x[0] -= cost
        num[i0:i1 + 1] += x
        cnt[i0:i1 + 1] += 1
    with np.errstate(invalid="ignore", divide="ignore"):
        return pd.Series(np.where(cnt > 0, num / np.maximum(cnt, 1), 0.0), index=days)


def random_tickers(ev: pd.DataFrame, px: Prices, hold: int, rng: np.random.Generator, cost: float = 0.001,
                   bench: str = "SPY", universe: Optional[list] = None) -> float:
    """Mean excess of the same filings with the ticker swapped for a random
    traded ticker (same dates, sides and holding period)."""
    uni = universe or sorted(set(ev["ticker"]))
    fake = ev[["filing_date", "filer", "side", "delay"]].copy()
    fake["filer_name"] = fake["filer"]
    fake["transaction_date"] = fake["filing_date"]
    fake["ticker"] = rng.choice(uni, size=len(fake))
    e = events(fake, px, hold, cost, bench)
    return float(e["excess"].mean()) if len(e) else np.nan
