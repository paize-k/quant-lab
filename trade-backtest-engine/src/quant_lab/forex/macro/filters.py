"""The four macro filters and two ways to apply them.

A filter answers one question: *may I open this trade now?* It sees the
pair, the direction and the time, and looks things up point in time, so it
cannot use anything that was not public yet.

* ``EventFilter``: no new trades from ``before`` minutes ahead of a
  scheduled high-impact release in either currency of the pair until
  ``after`` minutes past it. Optionally closes open trades just before one.
* ``CarryFilter``: don't open trades that *pay* more than ``max_pay``
  percentage points a year of interest (trade with the rate differential).
* ``DxyTrendFilter``: on dollar pairs, only trade in the direction of the
  dollar index trend (above/below its moving average).
* ``CotFilter``: don't join a crowded trade: no buying a currency that
  speculators are already historically long (COT index >= ``extreme``), no
  selling one they are historically short (<= 1 - ``extreme``).

Applying them:

* ``MacroFiltered(strategy, filters)`` wraps any event-driven strategy and
  turns its vetoed entries into "hold". Exits, stops and targets are never
  touched (a filter must not keep you in a losing trade).
* ``mask_weights(weights, filters)`` does the same for the daily portfolio
  strategies (time-series and cross-sectional momentum): any pair whose
  position the filters would not allow is held flat that day.
"""

from __future__ import annotations

import zlib
from collections import Counter
from datetime import datetime, timedelta
from typing import Dict, Iterable, Sequence

import numpy as np
import pandas as pd

from quant_lab.core.strategy import BaseStrategy, StrategyState
from quant_lab.core.types import Bar, Signal, SignalAction
from quant_lab.forex.macro.calendar import EventCalendar
from quant_lab.forex.macro.cot import CotBook
from quant_lab.forex.macro.pit import PointInTime
from quant_lab.forex.macro.rates import RateBook, split_pair


def exposures(pair: str, side: int) -> Dict[str, int]:
    """Currency exposure of a trade: long EUR_USD = long EUR, short USD."""
    base, quote = split_pair(pair)
    return {base: side, quote: -side}


class TradeFilter:
    name = "filter"

    def allows(self, pair: str, side: int, ts: datetime) -> bool:  # pragma: no cover - interface
        raise NotImplementedError

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.name})"


class EventFilter(TradeFilter):
    def __init__(self, calendar: EventCalendar, before_minutes: int = 60, after_minutes: int = 60,
                 flatten_minutes: int = 0):
        self.calendar = calendar
        self.before = timedelta(minutes=before_minutes)
        self.after = timedelta(minutes=after_minutes)
        self.flatten = timedelta(minutes=flatten_minutes)
        self.name = f"events -{before_minutes}/+{after_minutes}m" + (f", flatten {flatten_minutes}m" if flatten_minutes else "")

    def allows(self, pair: str, side: int, ts: datetime) -> bool:
        return not self.calendar.near(ts, split_pair(pair), self.before, self.after)

    def should_flatten(self, pair: str, ts: datetime) -> bool:
        """An event is due within ``flatten_minutes``: close before it."""
        return bool(self.flatten) and self.calendar.near(ts, split_pair(pair), self.flatten, timedelta(0))


class CarryFilter(TradeFilter):
    def __init__(self, rates: RateBook, max_pay: float = 0.0):
        self.rates, self.max_pay = rates, max_pay
        self.name = f"carry (pay <= {max_pay:g}%)"

    def allows(self, pair: str, side: int, ts: datetime) -> bool:
        d = self.rates.differential(pair, ts)
        return d is None or side * d >= -self.max_pay


class DxyTrendFilter(TradeFilter):
    def __init__(self, trend: PointInTime, sma_days: int = 100):
        self.trend = trend
        self.name = f"DXY trend ({sma_days}d)"

    def allows(self, pair: str, side: int, ts: datetime) -> bool:
        usd = exposures(pair, side).get("USD")
        if usd is None:
            return True                      # no dollar in the pair
        t = self.trend.asof(ts)
        return t is None or not np.isfinite(t) or t == 0 or usd == t


class CotFilter(TradeFilter):
    def __init__(self, cot: CotBook, extreme: float = 0.85):
        if not 0.5 < extreme <= 1.0:
            raise ValueError("extreme must be in (0.5, 1]")
        self.cot, self.extreme = cot, extreme
        self.name = f"COT crowding ({extreme:.0%})"

    def allows(self, pair: str, side: int, ts: datetime) -> bool:
        for ccy, e in exposures(pair, side).items():
            x = self.cot.crowding(ccy, ts)
            if x is None or not np.isfinite(x):
                continue
            if (e > 0 and x >= self.extreme) or (e < 0 and x <= 1 - self.extreme):
                return False
        return True


class RandomFilter(TradeFilter):
    """The control experiment: block a random share ``p`` of entries.

    Any filter that removes trades changes the result even when it knows
    nothing, simply because the strategy trades less (a losing strategy loses
    less). Comparing a real filter with a random one that blocks the *same
    share* of trades separates "the filter picks bad trades" from "the filter
    just trades less". Decisions are a fixed hash of (seed, pair, side, time
    bucket), so reruns are identical. ``bucket_days > 0`` makes a decision
    stick for that many days, like a slow regime filter (carry, dollar trend,
    COT) would; otherwise a blocked signal that fires again next bar would
    usually get through and the control would hardly trade less.
    """

    def __init__(self, p: float, seed: int = 0, bucket_days: int = 0):
        if not 0.0 <= p <= 1.0:
            raise ValueError("p must be in [0, 1]")
        self.p, self.seed, self.bucket_days = p, seed, bucket_days
        self.name = f"random {p:.0%} (seed {seed})"

    def allows(self, pair: str, side: int, ts: datetime) -> bool:
        key = pd.Timestamp(ts).value
        if self.bucket_days:
            key //= int(self.bucket_days * 86_400 * 1e9)
        u = zlib.crc32(f"{self.seed}|{pair}|{side}|{key}".encode()) / 2**32
        return u >= self.p


class MacroFiltered(BaseStrategy):
    """Wrap an event-driven strategy so ``filters`` can veto its entries.

    The engine fills an entry decided on bar ``t`` at the open of bar ``t+1``,
    which is the close time of bar ``t``. So filters are asked about
    ``bar.ts``: the moment the trade would actually be opened.
    """

    name = "macro_filtered"
    default_params: dict = {}

    def __init__(self, inner: BaseStrategy, filters: Sequence[TradeFilter], pair: str = ""):
        self.inner = inner
        self.filters = list(filters)
        self.pair = pair
        self.params = dict(inner.params)
        self.blocked: Counter = Counter()
        self.entries_seen = 0
        self.flattened = 0

    @property
    def warmup_bars(self) -> int:
        return self.inner.warmup_bars

    @property
    def max_history(self):
        return self.inner.max_history

    def reset(self) -> None:
        self.inner.reset()
        self.blocked.clear()
        self.entries_seen = self.flattened = 0

    def on_bar(self, bar: Bar, state: StrategyState) -> Signal:
        sig = self.inner.on_bar(bar, state)
        pair = bar.symbol or self.pair
        if sig.is_entry:
            self.entries_seen += 1
            for f in self.filters:
                if not f.allows(pair, int(sig.side), bar.ts):
                    self.blocked[f.name] += 1
                    return Signal.hold()
            return sig
        if not state.position.is_flat and sig.action is not SignalAction.EXIT:
            for f in self.filters:
                if isinstance(f, EventFilter) and f.should_flatten(pair, bar.ts):
                    self.flattened += 1
                    return Signal(SignalAction.EXIT, tag="macro:flatten_before_event")
        return sig

    def with_params(self, **params) -> "MacroFiltered":
        return MacroFiltered(self.inner.with_params(**params), self.filters, self.pair)

    def __repr__(self) -> str:
        return f"MacroFiltered({self.inner!r}, {[f.name for f in self.filters]})"


def mask_weights(weights: pd.DataFrame, filters: Iterable[TradeFilter]) -> pd.DataFrame:
    """Zero every (day, pair) weight whose direction the filters reject.
    ``weights`` is indexed by the time the position is set (a daily close)."""
    filters = list(filters)
    if not filters:
        return weights
    out = weights.copy()
    vals = out.to_numpy(copy=True)
    for j, pair in enumerate(out.columns):
        for i, ts in enumerate(out.index):
            w = vals[i, j]
            if not np.isfinite(w) or w == 0:
                continue
            side = 1 if w > 0 else -1
            if not all(f.allows(pair, side, ts) for f in filters):
                vals[i, j] = 0.0
    return pd.DataFrame(vals, index=out.index, columns=out.columns)
