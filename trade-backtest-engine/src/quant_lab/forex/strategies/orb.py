"""Opening range breakout (ORB) for index CFDs, as in Zarattini & Aziz (2023),
"Can Day Trading Really Be Profitable?" (5-minute ORB on QQQ).

The cash market opens at ``open_time`` (09:30 New York for US indices, 09:00
Frankfurt for the DAX). The first ``or_minutes`` of trading form the
**opening range** (OR). Overnight news and orders get priced in that burst,
and the idea is that its direction tends to carry on for the rest of the day.

Modes (``mode``):

* ``"candle"`` (the paper's rule): when the opening range closes, go long if
  it closed up (close > open), short if it closed down, nothing on a doji.
  Market order at the next bar's open.
* ``"breakout"`` (the classic rule): wait for a bar to *close* outside the
  range, then enter at the next bar's open in that direction. No new entries
  after ``entry_cutoff``.
* ``"long"``: always long when the range closes, with the same stop and exit.
  Not a strategy, a baseline: US indices drift up, so an ORB long has to beat
  a plain "buy the open" to show the opening range adds anything.

Stop (``stop``): ``"range"`` puts it at the other side of the opening range;
``"atr"`` puts it ``atr_frac`` x ATR(14) of the daily session range away (the
paper's later variant). Never closer than ``min_stop_atr`` x ATR.
Target: ``rr`` x the stop distance (``rr=10`` almost never fills, so the trade
is in effect held to the close). Exit at the bar that closes at
``close_time``, and any position still open on a new session date is closed.
One trade a day.

Trend filter (``ema``, 0 = off): an EMA of 5-minute closes, updated on every
bar including pre-market. A long needs the signal bar to close above it, a
short below it (the "first candle closes above the 12 EMA" rule from the
quantlabs TikTok). Mode ``"ema"`` takes the direction from the EMA alone: long
if the opening range closes above the EMA, short if below.

Exit (``exit``): ``"fixed"`` keeps the stop and target set at entry.
``"trail"`` also trails the stop ``trail_atr`` x ATR behind the best close
since entry (it only ever tightens), the "trail the stop as momentum
develops" rule from the quantlabs transcript. ``"ema"`` exits at the next
open once a bar closes on the wrong side of the EMA (momentum gone); it needs
``ema`` > 0. Both still close by the session close, and ``rr`` still caps
the target (use a large ``rr`` to let the trail do the work).

``ema_filter=False`` keeps the EMA for an ``"ema"`` exit but drops the entry
filter (the "same setting without the filter" baseline).

``flip`` / ``seed``: as in the IFVG strategy, mirror the direction with that
probability, for coin-flip baselines.
"""

from __future__ import annotations

import random
from datetime import date, datetime, time, timedelta
from typing import Optional

from quant_lab.core.indicators import EMA, Wilder
from quant_lab.core.strategy import BaseStrategy, StrategyState
from quant_lab.core.types import Bar, Side, Signal, SignalAction

_EPS = timedelta(seconds=1)


def _t(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


class OpeningRangeBreakout(BaseStrategy):
    name = "idx_orb"
    default_params = {
        "tz": "America/New_York", "open_time": "09:30", "close_time": "16:00", "entry_cutoff": "12:00",
        "or_minutes": 5, "mode": "candle", "stop": "range", "atr_frac": 0.1, "min_stop_atr": 0.02,
        "rr": 10.0, "atr_period": 14, "ema": 0, "flip": 0.0, "seed": 0,
        "exit": "fixed", "trail_atr": 0.25, "ema_filter": True,
    }

    def validate_params(self) -> None:
        p = self.params
        if p["mode"] not in ("candle", "breakout", "long", "ema"):
            raise ValueError("mode must be candle, breakout, long or ema")
        if p["ema"] < 0 or (p["mode"] == "ema" and not p["ema"]):
            raise ValueError("ema must be >= 0, and > 0 in ema mode")
        if p["exit"] not in ("fixed", "trail", "ema") or (p["exit"] == "ema" and not p["ema"]) or p["trail_atr"] <= 0:
            raise ValueError("exit must be fixed, trail or ema (ema needs ema > 0); trail_atr > 0")
        if p["stop"] not in ("range", "atr"):
            raise ValueError("stop must be range or atr")
        if p["or_minutes"] <= 0 or p["rr"] <= 0 or p["atr_frac"] <= 0:
            raise ValueError("or_minutes, rr and atr_frac must be positive")
        if not 0.0 <= p["flip"] <= 1.0:
            raise ValueError("flip must be in [0, 1]")
        if not (_t(p["open_time"]) < _t(p["entry_cutoff"]) <= _t(p["close_time"])):
            raise ValueError("need open_time < entry_cutoff <= close_time")

    @property
    def max_history(self):
        return 1

    def __init__(self, **params) -> None:
        super().__init__(**params)
        from zoneinfo import ZoneInfo
        self.zone = ZoneInfo(self.params["tz"])
        self.reset()

    def reset(self) -> None:
        p = self.params
        self.atr = Wilder(p["atr_period"])
        self.atr_value: Optional[float] = None
        self.ema = EMA(p["ema"]) if p["ema"] else None
        self.ema_value: Optional[float] = None
        self.rng = random.Random(p["seed"])
        self.day: Optional[date] = None
        self.sess_hi = self.sess_lo = self.sess_close = self.prev_close = None
        self.or_open = self.or_hi = self.or_lo = self.or_close = None
        self.or_done = False
        self.traded = False
        self.side = 0
        self.best = self.cur_stop = None

    # ---------------------------------------------------------- helpers
    def _local(self, ts: datetime) -> datetime:
        return (ts - _EPS).astimezone(self.zone)        # time inside the bar

    def _roll_day(self, d: date) -> None:
        """Close out yesterday's session range into the daily ATR."""
        if self.sess_hi is not None:
            tr = self.sess_hi - self.sess_lo
            if self.prev_close is not None:
                tr = max(tr, abs(self.sess_hi - self.prev_close), abs(self.sess_lo - self.prev_close))
            self.atr_value = self.atr.update(tr)
            self.prev_close = self.sess_close
        self.day = d
        self.sess_hi = self.sess_lo = self.sess_close = None
        self.or_open = self.or_hi = self.or_lo = self.or_close = None
        self.or_done = False
        self.traded = False

    # ------------------------------------------------------------- core
    def on_bar(self, bar: Bar, state: StrategyState) -> Signal:
        p = self.params
        loc = self._local(bar.ts)
        if self.ema is not None:
            v = self.ema.update(bar.close)
            self.ema_value = v if self.ema.ready else None
        if loc.date() != self.day:
            self._roll_day(loc.date())
            if state.position.side is not Side.FLAT:
                return Signal(SignalAction.EXIT, tag=self.name)       # never hold overnight

        t = loc.time()
        o, c = _t(p["open_time"]), _t(p["close_time"])
        in_session = o <= t < c
        if in_session:
            self.sess_hi = bar.high if self.sess_hi is None else max(self.sess_hi, bar.high)
            self.sess_lo = bar.low if self.sess_lo is None else min(self.sess_lo, bar.low)
            self.sess_close = bar.close

        bar_close_local = (bar.ts.astimezone(self.zone)).time()
        if state.position.side is not Side.FLAT:
            if not in_session or bar_close_local >= c or self._last_bar(bar, c):
                return Signal(SignalAction.EXIT, tag=self.name)
            return self._manage(bar, state)
        if not in_session or self.traded:
            return Signal.hold()

        or_end = (datetime.combine(loc.date(), o) + timedelta(minutes=p["or_minutes"])).time()
        if t < or_end:                                                  # still inside the opening range
            if self.or_open is None:
                self.or_open = bar.open
            self.or_hi = bar.high if self.or_hi is None else max(self.or_hi, bar.high)
            self.or_lo = bar.low if self.or_lo is None else min(self.or_lo, bar.low)
            self.or_close = bar.close
            if bar_close_local < or_end:
                return Signal.hold()
            self.or_done = True
            if p["mode"] == "breakout":
                return Signal.hold()
            if p["mode"] == "long":
                side = +1
            elif p["mode"] == "ema":
                side = 0 if self.ema_value is None else (1 if bar.close > self.ema_value else -1 if bar.close < self.ema_value else 0)
            else:
                side = 1 if self.or_close > self.or_open else -1 if self.or_close < self.or_open else 0
            return self._enter(side, bar)
        if not self.or_done or self.or_hi is None:
            return Signal.hold()                                        # missed the open (data gap)
        if p["mode"] == "breakout" and t < _t(p["entry_cutoff"]):
            if bar.close > self.or_hi:
                return self._enter(+1, bar)
            if bar.close < self.or_lo:
                return self._enter(-1, bar)
        return Signal.hold()

    def _manage(self, bar: Bar, state: StrategyState) -> Signal:
        """Trailing stop / EMA exit while a trade is open (decided on the closed bar)."""
        p = self.params
        side = 1 if state.position.side is Side.LONG else -1
        if p["exit"] == "ema" and self.ema_value is not None:
            if (side > 0 and bar.close < self.ema_value) or (side < 0 and bar.close > self.ema_value):
                return Signal(SignalAction.EXIT, tag=self.name)
        if p["exit"] == "trail" and self.atr_value is not None:
            self.best = bar.close if self.best is None else (max(self.best, bar.close) if side > 0 else min(self.best, bar.close))
            new = self.best - side * p["trail_atr"] * self.atr_value
            if self.cur_stop is None or (side > 0 and new > self.cur_stop) or (side < 0 and new < self.cur_stop):
                self.cur_stop = new
                return Signal(SignalAction.MODIFY, stop_loss=new, tag=self.name)
        return Signal.hold()

    def _last_bar(self, bar: Bar, close: time) -> bool:
        """True on the bar that closes at the session close."""
        return bar.ts.astimezone(self.zone).time() == close

    def _enter(self, side: int, bar: Bar) -> Signal:
        p = self.params
        if side == 0 or self.atr_value is None:
            return Signal.hold()
        if self.ema is not None and p["ema_filter"]:                    # trend filter on the signal bar
            if self.ema_value is None or (side > 0 and bar.close <= self.ema_value) or (side < 0 and bar.close >= self.ema_value):
                return Signal.hold()
        if p["flip"] and self.rng.random() < p["flip"]:
            side = -side
        ref = bar.close
        if p["stop"] == "range":
            dist = (ref - self.or_lo) if side > 0 else (self.or_hi - ref)
        else:
            dist = p["atr_frac"] * self.atr_value
        dist = max(dist, p["min_stop_atr"] * self.atr_value)
        if dist <= 0:
            return Signal.hold()
        self.traded = True
        self.best, self.cur_stop = ref, ref - side * dist
        action = SignalAction.ENTER_LONG if side > 0 else SignalAction.ENTER_SHORT
        return Signal(action, stop_loss=ref - side * dist, take_profit=ref + side * p["rr"] * dist, tag=self.name)
