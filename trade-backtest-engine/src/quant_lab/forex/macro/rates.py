"""Interest rates per currency, point in time, and the carry of a trade.

Holding a long EUR/USD position overnight earns the euro rate and pays the
dollar rate (roughly; brokers add a markup). The *rate differential*
``rate(base) - rate(quote)`` is therefore the yearly carry of a long position
in percentage points, and minus that for a short.

The rates are the same BIS central-bank policy rates the carry strategy uses
(``quant_lab.forex.momentum.policy_rates``, from
``forex/data/policy_rates_bis.csv``): one value per month, usable from the
first day of the *next* month, so a filter never sees a rate before it was
published. This module only wraps them in a point-in-time lookup so a filter
can ask "what was the differential at this exact moment?".
"""

from __future__ import annotations

from datetime import datetime
from typing import Dict, Mapping, Optional, Tuple

import pandas as pd

from quant_lab.forex.macro.pit import PointInTime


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

    @classmethod
    def from_wide(cls, wide: pd.DataFrame) -> "RateBook":
        """``wide``: one column per currency, indexed by the time each value
        became known (timezone-aware), as ``momentum.policy_rates()`` returns."""
        return cls({c: PointInTime(wide[c]) for c in wide.columns})

    @classmethod
    def bis(cls, path=None) -> "RateBook":
        """BIS policy-rate history: the project's file, or a fresher copy
        (same format) such as the one fetch_macro_data.py writes."""
        from quant_lab.forex.momentum import RATES_CSV, policy_rates
        return cls.from_wide(policy_rates(path or RATES_CSV))
