"""Short-term interest rates per currency, point in time, and carry.

Holding a long EUR/USD position overnight earns the euro rate and pays the
dollar rate (roughly; brokers add a markup). The *rate differential*
``rate(base) - rate(quote)`` is therefore the yearly carry of a long position
in percentage points, and minus that for a short.

Sources (FRED, no key needed). Where a daily policy or overnight rate exists
it is used; otherwise the OECD monthly short rate:

======  ==================  =======  =============================================
ccy     FRED series         freq     meaning
======  ==================  =======  =============================================
USD     DFF                 daily    effective Fed funds rate
EUR     ECBDFR              daily    ECB deposit facility rate
GBP     IUDSOIA             daily    SONIA (sterling overnight rate)
JPY     IRSTCI01JPM156N     monthly  Japan call money rate (OECD)
CHF     IR3TIB01CHM156N     monthly  Swiss 3-month rate (OECD)
CAD     IRSTCI01CAM156N     monthly  Canada overnight rate (OECD)
AUD     IRSTCI01AUM156N     monthly  Australia overnight rate (OECD)
======  ==================  =======  =============================================

**When is a value known?** A daily rate for day ``d`` is published the next
business day, so it becomes usable two calendar days later (00:00 UTC on
``d + 2``). A monthly value is the average over the month, so it is usable
the day after the month ends. Both err on the late side.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, Mapping, Optional, Tuple

import pandas as pd

from quant_lab.forex.macro.pit import PointInTime

RATE_SOURCES: Dict[str, Tuple[str, str]] = {
    "USD": ("DFF", "daily"),
    "EUR": ("ECBDFR", "daily"),
    "GBP": ("IUDSOIA", "daily"),
    "JPY": ("IRSTCI01JPM156N", "monthly"),
    "CHF": ("IR3TIB01CHM156N", "monthly"),
    "CAD": ("IRSTCI01CAM156N", "monthly"),
    "AUD": ("IRSTCI01AUM156N", "monthly"),
}


def available_at(obs_dates: pd.DatetimeIndex, freq: str) -> pd.DatetimeIndex:
    """When each observation became public (UTC), per the rules above."""
    idx = pd.DatetimeIndex(obs_dates)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")
    if freq == "daily":
        return idx + pd.Timedelta(days=2)
    if freq == "monthly":
        return idx + pd.offsets.MonthBegin(1) + pd.Timedelta(days=1)
    raise ValueError(f"unknown frequency {freq!r}")


def split_pair(pair: str) -> Tuple[str, str]:
    base, quote = pair.upper().replace("/", "_").split("_")
    return base, quote


class RateBook:
    """Rate per currency (percent per year), looked up point in time."""

    def __init__(self, rates: Mapping[str, PointInTime]):
        self.rates: Dict[str, PointInTime] = dict(rates)

    def rate(self, currency: str, ts: datetime) -> Optional[float]:
        pit = self.rates.get(currency)
        return None if pit is None else pit.asof(ts)

    def differential(self, pair: str, ts: datetime) -> Optional[float]:
        """Yearly carry of a *long* ``pair`` position in percentage points:
        rate(base) - rate(quote). ``None`` if either rate is unknown at ``ts``."""
        base, quote = split_pair(pair)
        rb, rq = self.rate(base, ts), self.rate(quote, ts)
        return None if rb is None or rq is None else rb - rq

    def differential_frame(self, pairs, index: pd.DatetimeIndex) -> pd.DataFrame:
        """Differentials for many pairs at many times (vectorised)."""
        out = {}
        for p in pairs:
            b, q = split_pair(p)
            if b in self.rates and q in self.rates:
                out[p] = self.rates[b].asof_index(index) - self.rates[q].asof_index(index)
        return pd.DataFrame(out, index=index)

    # ---- storage -------------------------------------------------------------
    @staticmethod
    def frame_from_observations(obs: Mapping[str, pd.Series]) -> pd.DataFrame:
        """Long table ``available_at, currency, rate, series`` from raw FRED
        observations keyed by currency."""
        parts = []
        for ccy, s in obs.items():
            sid, freq = RATE_SOURCES[ccy]
            parts.append(pd.DataFrame({"available_at": available_at(s.index, freq), "currency": ccy,
                                       "rate": s.to_numpy(dtype=float), "series": sid,
                                       "observation_date": pd.DatetimeIndex(s.index).strftime("%Y-%m-%d")}))
        return pd.concat(parts, ignore_index=True)

    @classmethod
    def from_frame(cls, df: pd.DataFrame) -> "RateBook":
        at = pd.to_datetime(df["available_at"], utc=True)
        return cls({c: PointInTime(pd.Series(g["rate"].to_numpy(), index=pd.DatetimeIndex(at[g.index])))
                    for c, g in df.groupby("currency")})

    @classmethod
    def from_csv(cls, path: Path) -> "RateBook":
        return cls.from_frame(pd.read_csv(path))
