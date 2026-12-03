"""Inverse fair value gap (IFVG), the ICT-style candle pattern, written as
mechanical rules so it can be backtested.

A **fair value gap** (FVG) is a three-candle pattern where price moved so fast
that the wicks of candle 1 and candle 3 do not overlap:

* bullish FVG: ``low[t] > high[t-2]``, the gap is ``[high[t-2], low[t]]``
* bearish FVG: ``high[t] < low[t-2]``, the gap is ``[high[t], low[t-2]]``

The usual story is that a gap is "unfinished business" that price returns to.
An **inversion** is when price does not respect the gap but *closes through
it*. The gap then flips role:

* a bearish FVG that a candle closes **above** becomes support: go **long**;
* a bullish FVG that a candle closes **below** becomes resistance: go **short**.

Rules used here (all decided on closed bars, nothing peeks ahead):

* A gap counts only if it is at least ``min_gap_atr`` x ATR tall, and only
  while it is younger than ``max_age`` bars. A gap is used once: after it
  inverts (or is closed through the other way) it is dropped.
* **Entry**: ``entry="close"`` buys/sells at the next bar's open after the
  inversion candle closes. ``entry="retest"`` instead rests a limit order at
  the near edge of the gap (top of the gap for a long) for up to
  ``retest_bars`` bars, the "wait for the retest" version traders teach.
* **Stop**: beyond the far edge of the gap, plus ``stop_buffer_atr`` x ATR.
  It is never closer than ``min_stop_atr`` x ATR, so spread doesn't eat
  tiny-stop trades.
* **Target**: ``rr`` times the stop distance (fixed R:R, e.g. 2R).
* **Time exit**: flat after ``max_hold`` bars if neither was hit.
* ``killzones=True`` only takes signals from candles that close in the
  London (07:00-10:00 UTC) or New York (12:00-15:00 UTC) morning, the
  "killzones" ICT courses use.
* ``bias_ema>0`` only takes longs above EMA(``bias_ema``) and shorts below
  (a higher-timeframe "bias" stand-in).

``flip`` exists for the random baseline only: with probability ``flip`` (from
``seed``) each signal is mirrored around the signal candle's close, so a long
becomes a short with the same stop and target distances. ``flip=0.5`` is a
coin-flip direction at exactly the same moments, ``flip=1`` trades the
opposite of every signal.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import time
from typing import List, Optional

from quant_lab.core.indicators import ATR, EMA
from quant_lab.core.strategy import BaseStrategy, StrategyState
from quant_lab.core.types import Bar, OrderType, Side, Signal, SignalAction
from quant_lab.forex.strategies._tools import in_hours

KILLZONES = ((time(7, 0), time(10, 0)), (time(12, 0), time(15, 0)))


@dataclass
class Gap:
    side: int          # +1 bullish FVG (support), -1 bearish FVG (resistance)
    top: float
    bottom: float
    born: int          # bar index of the third candle


@dataclass
class Setup:
    side: int          # trade direction
    entry: float       # limit price (near edge of the gap)
    stop: float
    target: float
    expires: int       # last bar index the limit may be re-issued on


class IFVG(BaseStrategy):
    name = "fx_ifvg"
    default_params = {
        "min_gap_atr": 0.25, "max_age": 30, "entry": "close", "retest_bars": 6,
        "rr": 2.0, "stop_buffer_atr": 0.1, "min_stop_atr": 0.5, "max_hold": 48,
        "atr_period": 14, "killzones": False, "bias_ema": 0,
        "flip": 0.0, "seed": 0,
    }

    def validate_params(self) -> None:
        p = self.params
        if p["entry"] not in ("close", "retest"):
            raise ValueError("entry must be 'close' or 'retest'")
        if p["rr"] <= 0 or p["min_gap_atr"] < 0 or p["max_age"] < 1 or p["max_hold"] < 1:
            raise ValueError("rr > 0, min_gap_atr >= 0, max_age >= 1, max_hold >= 1 required")
        if not 0.0 <= p["flip"] <= 1.0:
            raise ValueError("flip must be in [0, 1]")

    @property
    def max_history(self):
        return 3

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self.reset()

    def reset(self) -> None:
        p = self.params
        self.atr = ATR(p["atr_period"])
        self.ema = EMA(p["bias_ema"]) if p["bias_ema"] else None
        self.gaps: List[Gap] = []
        self.setup: Optional[Setup] = None
        self.i = -1
        self.held = 0
        self.rng = random.Random(p["seed"])

    # -------------------------------------------------------------- core
    def on_bar(self, bar: Bar, state: StrategyState) -> Signal:
        p = self.params
        self.i += 1
        atr = self.atr.update(bar.high, bar.low, bar.close)
        ema = self.ema.update(bar.close) if self.ema else None
        signal = self._inversions(bar, atr, ema)
        self._new_gap(state, atr)

        if state.position.side is not Side.FLAT:
            self.setup = None
            self.held += 1
            if self.held >= p["max_hold"]:
                return Signal(SignalAction.EXIT, tag=self.name)
            return Signal.hold()
        self.held = 0

        if signal is not None:
            self.setup = signal
        s = self.setup
        if s is None:
            return Signal.hold()
        if p["entry"] == "close":
            self.setup = None
            return self._order(s, OrderType.MARKET, bar)
        if self.i > s.expires or (s.side > 0 and bar.close <= s.stop) or (s.side < 0 and bar.close >= s.stop):
            self.setup = None
            return Signal.hold()
        if (s.side > 0 and bar.close <= s.entry) or (s.side < 0 and bar.close >= s.entry):
            return Signal.hold()          # price already back inside: a limit there would fill as market; wait
        return self._order(s, OrderType.LIMIT, bar)

    def _order(self, s: Setup, otype: OrderType, bar: Bar) -> Signal:
        action = SignalAction.ENTER_LONG if s.side > 0 else SignalAction.ENTER_SHORT
        kw = {"entry_price": s.entry} if otype is OrderType.LIMIT else {}
        return Signal(action, order_type=otype, stop_loss=s.stop, take_profit=s.target, tag=self.name, **kw)

    # ----------------------------------------------------------- pattern
    def _new_gap(self, state: StrategyState, atr: Optional[float]) -> None:
        h = state.history
        if len(h) < 3 or atr is None:
            return
        c1, c3 = h[-3], h[-1]
        min_h = self.params["min_gap_atr"] * atr
        if c3.low > c1.high and c3.low - c1.high >= min_h:
            self.gaps.append(Gap(+1, c3.low, c1.high, self.i))
        elif c3.high < c1.low and c1.low - c3.high >= min_h:
            self.gaps.append(Gap(-1, c1.low, c3.high, self.i))

    def _inversions(self, bar: Bar, atr: Optional[float], ema: Optional[float]) -> Optional[Setup]:
        """Drop stale gaps; return a setup if this bar closed through one."""
        p = self.params
        keep, found = [], None
        for g in self.gaps:
            if self.i - g.born > p["max_age"]:
                continue
            if g.side < 0 and bar.close > g.top:          # bearish gap reclaimed -> long
                found = found or self._setup(+1, g, bar, atr, ema)
                continue
            if g.side > 0 and bar.close < g.bottom:       # bullish gap lost -> short
                found = found or self._setup(-1, g, bar, atr, ema)
                continue
            keep.append(g)
        self.gaps = keep
        return found

    def _setup(self, side: int, g: Gap, bar: Bar, atr: Optional[float], ema: Optional[float]) -> Optional[Setup]:
        p = self.params
        if atr is None or self.i < p["atr_period"]:
            return None
        if p["killzones"] and not any(in_hours(bar.ts, a, b) for a, b in KILLZONES):
            return None
        if self.ema is not None and (not self.ema.ready or (side > 0 and bar.close < ema) or (side < 0 and bar.close > ema)):
            return None
        buf = p["stop_buffer_atr"] * atr
        entry = bar.close if p["entry"] == "close" else (g.top if side > 0 else g.bottom)
        stop = g.bottom - buf if side > 0 else g.top + buf
        dist = max(abs(entry - stop), p["min_stop_atr"] * atr)
        if p["flip"] and self.rng.random() < p["flip"]:
            # mirror around the signal close: same distances, other direction
            c = bar.close
            entry, side = 2 * c - entry, -side
        stop = entry - side * dist
        target = entry + side * p["rr"] * dist
        return Setup(side, entry, stop, target, self.i + p["retest_bars"])
