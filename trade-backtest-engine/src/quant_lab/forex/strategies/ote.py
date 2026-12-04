"""Optimal trade entry (OTE) pullback for index CFDs: the free half of the
"OTEX" idea from Praise's TikTok (4 Dec 2026), an ICT concept.

The story: after price makes a strong move that breaks structure (a new swing
high above the last one), big players buy the pullback into the 62-79%
Fibonacci retracement of that move, the "optimal trade entry" zone. The full
OTEX setup adds options call/put walls (GEX), which needs paid open-interest
data, so this class tests the part a chart can see. **Does a limit order in
the 62-79% zone of an impulse leg do better than the same order at a random
depth of the leg?**

Swings (``pivot`` = k): bar ``i`` is a swing high if its high is the highest
of bars ``i-k .. i+k`` (a "fractal"). It is only known ``k`` bars later, so
it is confirmed at bar ``i+k`` and nothing peeks ahead.

Bullish setup, checked when a new swing high ``H`` is confirmed:

* the last confirmed swing low ``L`` came before ``H``,
* the leg is big: ``H - L >= min_leg_atr x daily ATR``,
* it broke structure: ``H`` is above the swing high that came before ``L``.

Then a buy limit rests at ``E = H - fib x (H - L)`` (fib 0.62, 0.705 or 0.79),
re-sent each bar for up to ``max_wait`` bars, cancelled if a bar closes below
the stop or a newer setup replaces it. If price is already at or below ``E``
when the swing is confirmed, there's no setup (the limit would fill like a
market order). Stop: ``L - stop_buffer_atr x ATR``. Target: ``H`` (``target
= "swing"``, the leg's high) or ``H + 0.27 x leg`` (``"ext"``, ICT's -27%
extension). Bearish setups are the mirror image.

Inside the cash session only, swings are reset each day, at most
``max_trades`` a day, no entries after ``entry_cutoff``, flat by the close.

Baselines:

* ``fib="random"``: the depth is drawn uniformly from 0.3..0.9 for each
  setup (``seed``). If the 62-79% zone is special, this should do worse.
* ``flip``: with probability ``flip`` the trade is reversed at the same
  price: a sell stop at ``E`` instead of a buy limit, with the same stop and
  target distances mirrored. ``flip=0.5`` is a coin flip, ``flip=1`` always
  bets the pullback keeps going.
* ``sides="long"``: bullish setups only (indices drift up).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import List, Optional

from quant_lab.core.indicators import Wilder
from quant_lab.core.strategy import BaseStrategy, StrategyState
from quant_lab.core.types import Bar, OrderType, Side, Signal, SignalAction

_EPS = timedelta(seconds=1)
EXT = 0.27


def _t(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


@dataclass
class Setup:
    side: int          # +1 buy limit, -1 sell limit (before any flip)
    entry: float
    stop: float
    target: float
    born: int          # bar count when armed
    flipped: bool = False
    sent: bool = False  # an order went out on the last bar


class OTEPullback(BaseStrategy):
    name = "idx_ote"
    default_params = {
        "tz": "America/New_York", "open_time": "09:30", "close_time": "16:00", "entry_cutoff": "15:00",
        "pivot": 3, "fib": 0.705, "min_leg_atr": 0.25, "target": "swing", "max_wait": 24,
        "stop_buffer_atr": 0.02, "max_trades": 2, "atr_period": 14, "sides": "both",
        "flip": 0.0, "seed": 0,
    }

    def validate_params(self) -> None:
        p = self.params
        if p["fib"] != "random" and not (0.0 < float(p["fib"]) < 1.0):
            raise ValueError("fib must be in (0, 1) or 'random'")
        if p["target"] not in ("swing", "ext"):
            raise ValueError("target must be swing or ext")
        if p["sides"] not in ("both", "long"):
            raise ValueError("sides must be both or long")
        if p["pivot"] < 1 or p["max_wait"] < 1 or p["max_trades"] < 1 or p["min_leg_atr"] < 0:
            raise ValueError("pivot, max_wait, max_trades must be >= 1 and min_leg_atr >= 0")
        if not 0.0 <= p["flip"] <= 1.0:
            raise ValueError("flip must be in [0, 1]")
        if not (_t(p["open_time"]) < _t(p["entry_cutoff"]) <= _t(p["close_time"])):
            raise ValueError("need open_time < entry_cutoff <= close_time")

    @property
    def max_history(self):
        return 2

    def __init__(self, **params) -> None:
        super().__init__(**params)
        from zoneinfo import ZoneInfo
        self.zone = ZoneInfo(self.params["tz"])
        self.reset()

    def reset(self) -> None:
        p = self.params
        self.atr = Wilder(p["atr_period"])
        self.atr_value: Optional[float] = None
        self.rng = random.Random(p["seed"])
        self.fib_rng = random.Random(p["seed"] + 7919)
        self.day: Optional[date] = None
        self.sess_hi = self.sess_lo = self.sess_close = self.prev_close = None
        self.n = 0
        self._new_session()

    def _new_session(self) -> None:
        self.highs: List[float] = []
        self.lows: List[float] = []
        self.swing_highs: List[tuple] = []   # (bar index, price), in order of confirmation
        self.swing_lows: List[tuple] = []
        self.setup: Optional[Setup] = None
        self.trades = 0

    # ---------------------------------------------------------- helpers
    def _local(self, ts: datetime) -> datetime:
        return (ts - _EPS).astimezone(self.zone)

    def _roll_day(self, d: date) -> None:
        if self.sess_hi is not None:
            tr = self.sess_hi - self.sess_lo
            if self.prev_close is not None:
                tr = max(tr, abs(self.sess_hi - self.prev_close), abs(self.sess_lo - self.prev_close))
            self.atr_value = self.atr.update(tr)
            self.prev_close = self.sess_close
        self.day = d
        self.sess_hi = self.sess_lo = self.sess_close = None
        self._new_session()

    def _confirm_swings(self) -> List[str]:
        """Confirm the pivot ``k`` bars back, if any. Returns which kinds were new."""
        k = self.params["pivot"]
        i = len(self.highs) - 1 - k
        if i < k:
            return []
        new = []
        win_h = self.highs[i - k:i + k + 1]
        win_l = self.lows[i - k:i + k + 1]
        if self.highs[i] == max(win_h) and win_h.index(self.highs[i]) == k:
            self.swing_highs.append((i, self.highs[i]))
            new.append("high")
        if self.lows[i] == min(win_l) and win_l.index(self.lows[i]) == k:
            self.swing_lows.append((i, self.lows[i]))
            new.append("low")
        return new

    def _fib(self) -> float:
        f = self.params["fib"]
        return self.fib_rng.uniform(0.3, 0.9) if f == "random" else float(f)

    def _arm(self, side: int, close: float) -> None:
        """Arm a setup on the newest swing of ``side``'s kind (high for longs)."""
        p = self.params
        if side > 0:
            if not self.swing_lows or len(self.swing_highs) < 1:
                return
            hi_i, H = self.swing_highs[-1]
            lows = [s for s in self.swing_lows if s[0] < hi_i]
            if not lows:
                return
            lo_i, L = lows[-1]
            before = [s for s in self.swing_highs[:-1] if s[0] < lo_i]
            if not before or H <= before[-1][1]:
                return
            ext, far = H, L
        else:
            if not self.swing_highs or len(self.swing_lows) < 1:
                return
            lo_i, L = self.swing_lows[-1]
            highs = [s for s in self.swing_highs if s[0] < lo_i]
            if not highs:
                return
            hi_i, H = highs[-1]
            before = [s for s in self.swing_lows[:-1] if s[0] < hi_i]
            if not before or L >= before[-1][1]:
                return
            ext, far = L, H
        leg = H - L
        if leg <= 0 or leg < p["min_leg_atr"] * self.atr_value:
            return
        f = self._fib()
        entry = ext - side * f * leg
        stop = far - side * p["stop_buffer_atr"] * self.atr_value
        target = ext + side * (EXT * leg if p["target"] == "ext" else 0.0)
        if (side > 0 and close <= entry) or (side < 0 and close >= entry):
            return                                   # already in or through the zone: no limit possible
        flipped = bool(p["flip"]) and self.rng.random() < p["flip"]
        self.setup = Setup(side, entry, stop, target, self.n, flipped)

    def _order(self, s: Setup) -> Signal:
        if not s.flipped:
            action = SignalAction.ENTER_LONG if s.side > 0 else SignalAction.ENTER_SHORT
            return Signal(action, order_type=OrderType.LIMIT, entry_price=s.entry,
                          stop_loss=s.stop, take_profit=s.target, tag=self.name)
        # reversed: stop order at the same price, distances mirrored
        risk, reward = abs(s.entry - s.stop), abs(s.target - s.entry)
        side = -s.side
        action = SignalAction.ENTER_LONG if side > 0 else SignalAction.ENTER_SHORT
        return Signal(action, order_type=OrderType.STOP, entry_price=s.entry,
                      stop_loss=s.entry - side * risk, take_profit=s.entry + side * reward, tag=self.name)

    # ------------------------------------------------------------- core
    def on_bar(self, bar: Bar, state: StrategyState) -> Signal:
        p = self.params
        loc = self._local(bar.ts)
        if loc.date() != self.day:
            self._roll_day(loc.date())
            if state.position.side is not Side.FLAT:
                return Signal(SignalAction.EXIT, tag=self.name)

        t = loc.time()
        c = _t(p["close_time"])
        if not (_t(p["open_time"]) <= t < c):
            if state.position.side is not Side.FLAT:
                return Signal(SignalAction.EXIT, tag=self.name)
            return Signal.hold()

        self.n += 1
        self.sess_hi = bar.high if self.sess_hi is None else max(self.sess_hi, bar.high)
        self.sess_lo = bar.low if self.sess_lo is None else min(self.sess_lo, bar.low)
        self.sess_close = bar.close
        self.highs.append(bar.high)
        self.lows.append(bar.low)
        new = self._confirm_swings()

        s = self.setup
        if s is not None and s.sent and ((s.side > 0 and bar.low <= s.entry) or (s.side < 0 and bar.high >= s.entry)):
            self.setup = None                          # the order sent last bar was reached: used up
            self.trades += 1
        if s is not None:
            s.sent = False

        if state.position.side is not Side.FLAT:
            if bar.ts.astimezone(self.zone).time() >= c:
                return Signal(SignalAction.EXIT, tag=self.name)
            return Signal.hold()
        if self.atr_value is None:
            return Signal.hold()

        if "high" in new:
            self._arm(+1, bar.close)
        if "low" in new and p["sides"] == "both":
            self._arm(-1, bar.close)

        s = self.setup
        if s is None:
            return Signal.hold()
        if (t >= _t(p["entry_cutoff"]) or self.trades >= p["max_trades"]
                or self.n - s.born >= p["max_wait"]
                or (s.side > 0 and bar.close <= s.stop) or (s.side < 0 and bar.close >= s.stop)):
            self.setup = None
            return Signal.hold()
        if (s.side > 0 and bar.close <= s.entry) or (s.side < 0 and bar.close >= s.entry):
            return Signal.hold()                       # closed through the entry without a fill: wait
        s.sent = True
        return self._order(s)
