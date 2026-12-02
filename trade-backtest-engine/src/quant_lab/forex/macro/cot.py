"""CFTC Commitments of Traders: how crowded is each currency?

Every Tuesday the CFTC records the positions of each trader category in the
CME currency futures and publishes them on Friday at 15:30 New York time.
In the *Traders in Financial Futures* report, "leveraged funds" are hedge
funds and CTAs: the speculators.

Positioning measure: leveraged funds' net position as a share of open
interest, ``net = (long - short) / OI``. On its own the level means little
(each currency has its own normal), so it is turned into a **COT index**:
the percentile of this week's ``net`` among the last ``lookback`` weeks,
from 0 (most short in that window) to 1 (most long). Only past and current
reports go into each value, so there is no lookahead.

**When is a report known?** It is dated Tuesday and released Friday, but
holidays push releases to Monday and the US government shutdowns of 2013,
2018-19 and 2025 delayed them by weeks. To stay safe each report is treated
as usable from the *next* Tuesday 00:00 UTC (report date + 7 days), and
reports caught in a shutdown only from the date the backlog had been
cleared (see ``SHUTDOWN_DELAYS``; those dates err late).
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from quant_lab.forex.macro.pit import PointInTime

# (first report date affected, last report date affected, usable from) — conservative
SHUTDOWN_DELAYS = [
    ("2013-09-30", "2013-10-22", "2013-11-15"),
    ("2018-12-21", "2019-02-26", "2019-03-09"),
    ("2025-09-29", "2025-12-31", "2026-01-31"),
]


def report_available_at(report_dates: pd.Series, delay_days: int = 7) -> pd.Series:
    rd = pd.to_datetime(report_dates)
    at = rd + pd.Timedelta(days=delay_days)
    for a, b, usable in SHUTDOWN_DELAYS:
        hit = (rd >= pd.Timestamp(a)) & (rd <= pd.Timestamp(b))
        at = at.where(~hit, np.maximum(at, pd.Timestamp(usable)))
    return at.dt.tz_localize("UTC")


def cot_index(net: pd.Series, lookback: int) -> pd.Series:
    """Percentile (0..1) of each value among itself and the previous
    ``lookback - 1`` values. Needs at least half a window."""
    def pct(w: np.ndarray) -> float:
        return float((w[:-1] < w[-1]).sum() + 0.5 * (w[:-1] == w[-1]).sum()) / max(len(w) - 1, 1)
    return net.rolling(lookback, min_periods=max(lookback // 2, 2)).apply(pct, raw=True)


class CotBook:
    """COT index per currency, point in time."""

    def __init__(self, raw: pd.DataFrame, lookback: int = 156, delay_days: int = 7):
        self.raw = raw.copy()
        self.lookback = lookback
        self.index: Dict[str, PointInTime] = {}
        self.net: Dict[str, pd.Series] = {}
        for ccy, g in raw.sort_values("report_date").groupby("currency"):
            net = ((g["lev_long"] - g["lev_short"]) / g["open_interest"].replace(0, np.nan)).to_numpy()
            at = report_available_at(g["report_date"], delay_days).to_numpy()
            s = pd.Series(net, index=pd.DatetimeIndex(at))
            self.net[ccy] = s
            self.index[ccy] = PointInTime(cot_index(s.reset_index(drop=True), lookback).set_axis(s.index))

    def crowding(self, currency: str, ts: datetime) -> Optional[float]:
        """COT index of ``currency`` usable at ``ts`` (None if unknown, e.g. USD)."""
        pit = self.index.get(currency)
        return None if pit is None else pit.asof(ts)

    @classmethod
    def from_csv(cls, path: Path, **kw) -> "CotBook":
        return cls(pd.read_csv(path, parse_dates=["report_date"]), **kw)
