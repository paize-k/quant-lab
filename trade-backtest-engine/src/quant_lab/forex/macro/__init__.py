"""Macro and event filters for forex (Milestone 5).

Every piece of macro data here is stored *point in time*: each value carries
the moment it became public (``available_at``), and a lookup at time ``t``
only ever sees values with ``available_at <= t``. That is what keeps a
backtest from trading on information nobody had yet.

* ``calendar``: scheduled high-impact releases (US jobs, CPI, retail sales,
  GDP, FOMC decisions) and a fast "is there news near this time?" check.
* ``rates``: the project's BIS policy rates as a point-in-time lookup, and
  pair differentials (the carry you earn or pay for holding a position).
* ``cot``: CFTC Commitments of Traders positioning of leveraged funds in the
  currency futures, as a 0-1 "how crowded" index.
* ``dxy``: the US dollar index rebuilt from the FX candles, and its trend.
* ``filters``: the four filters, a strategy wrapper that vetoes entries, and
  a weight mask for the daily portfolio strategies.
* ``sources``: downloaders for the public data (used by fetch_macro_data.py).
"""

from quant_lab.forex.macro.calendar import Event, EventCalendar
from quant_lab.forex.macro.cot import CotBook
from quant_lab.forex.macro.dxy import dxy_from_closes
from quant_lab.forex.macro.filters import (
    CarryFilter, CotFilter, DxyTrendFilter, EventFilter, MacroFiltered, RandomFilter, TradeFilter, mask_weights,
)
from quant_lab.forex.macro.pit import PointInTime
from quant_lab.forex.macro.rates import RateBook

__all__ = [
    "Event", "EventCalendar", "CotBook", "dxy_from_closes", "RateBook", "PointInTime",
    "TradeFilter", "EventFilter", "CarryFilter", "DxyTrendFilter", "CotFilter", "MacroFiltered", "RandomFilter", "mask_weights",
]
