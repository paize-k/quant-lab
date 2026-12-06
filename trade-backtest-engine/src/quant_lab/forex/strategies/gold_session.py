"""Gold session breakout: an intraday rule small enough to copy onto a
$2,500 prop account.

Why intraday: on a $2.5k Alpha Direct account the most one instrument may
lose is about $25. The smallest gold order there (0.01 lot = 1 ounce) loses
$1 per $1 the price moves, so the stop has to sit within about $20 of the
entry. In late 2026 gold moves about $14 an hour, $30 every four hours and
$80 a day, so only an hourly-scale stop fits. A daily trend system (stops
$100+ away) would be skipped on every signal.

The rule, all on New York clock times (the prop firm's day starts at 17:00
New York, and so does this strategy's):

* **Range**: the high and low of a quiet session before the entry window.
  ``window="london"``: the Asian session 19:00-03:00, entries 03:00-08:00
  (the London morning). ``window="ny"``: the London morning 03:00-08:00,
  entries 08:00-12:00 (the New York morning).
* **Entry**: the first hourly candle in the entry window that *closes*
  above the range (long) or below it (short). Market order at the next
  candle's open. One trade a day.
* **Stop**: ``atr_stop`` x ATR(14) of hourly candles from the entry close.
  It is not at the other side of the range: gold's Asian range is often $30+,
  too wide for the prop account.
* **Target**: ``rr`` x the stop distance.
* **Exit**: anything still open is closed by the candle that closes at
  ``exit_time`` (16:00, an hour before the daily close), every day. So the
  bot never holds overnight, and never over the weekend.
* **News**: no entry on a candle that closes at a time in ``no_entry_at``
  (default 10:00 and 14:00 New York). The order would be placed at that
  minute, which is when US 10:00 releases (ISM, JOLTS, consumer confidence,
  new home sales) and FOMC decisions (14:00) come out. 08:30 releases land
  in the middle of a candle, 30 minutes before any order.
* **Trend filter** (``ema``, 0 = off): a long needs the entry candle to
  close above an EMA of hourly closes, a short below it.

Baselines for the lab: ``mode="long"`` buys every range breakout in either
direction (gold went from $1,200 to $4,000 in the test years, so "long gold
days make money" proves nothing on its own), and ``flip``/``seed`` mirror
the direction at random (coin-flip versions of the same trades).
"""

from __future__ import annotations

import random
from datetime import date, datetime, time, timedelta
from typing import Optional

from quant_lab.core.indicators import ATR, EMA
from quant_lab.core.strategy import BaseStrategy, StrategyState
from quant_lab.core.types import Bar, Side, Signal, SignalAction

_EPS = timedelta(seconds=1)
DAY_START = 17 * 60                    # 17:00 New York, the FX/metals day roll
WINDOWS = {                            # range start, entry start (= range end), entry end
    "london": ("19:00", "03:00", "08:00"),
    "ny": ("03:00", "08:00", "12:00"),
}


def _t(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def _m(t: time) -> int:
    """Minutes since 17:00 New York, so 19:00 -> 03:00 is an ordinary interval."""
    return (t.hour * 60 + t.minute - DAY_START) % 1440


class GoldSessionBreakout(BaseStrategy):
    name = "gold_session"
    default_params = {
        "tz": "America/New_York", "window": "ny", "exit_time": "16:00",
        "atr_period": 14, "atr_stop": 1.0, "rr": 2.0, "ema": 0,
        "no_entry_at": ("10:00", "14:00"), "mode": "breakout", "flip": 0.0, "seed": 0,
    }

    def validate_params(self) -> None:
        p = self.params
        if p["window"] not in WINDOWS:
            raise ValueError(f"window must be one of {sorted(WINDOWS)}")
        if p["mode"] not in ("breakout", "long"):
            raise ValueError("mode must be breakout or long")
        if p["atr_stop"] <= 0 or p["rr"] <= 0 or p["atr_period"] < 2 or p["ema"] < 0:
            raise ValueError("atr_stop and rr must be positive, atr_period >= 2, ema >= 0")
        if not 0.0 <= p["flip"] <= 1.0:
            raise ValueError("flip must be in [0, 1]")
        _, _, end = WINDOWS[p["window"]]
        if _m(_t(end)) > _m(_t(p["exit_time"])):
            raise ValueError("exit_time must come after the entry window")

    @property
    def max_history(self):
        return 1

    def __init__(self, **params) -> None:
        super().__init__(**params)
        from zoneinfo import ZoneInfo
        self.zone = ZoneInfo(self.params["tz"])
        rs, es, ee = WINDOWS[self.params["window"]]
        self.range_start, self.entry_start, self.entry_end = _m(_t(rs)), _m(_t(es)), _m(_t(ee))
        self.exit_m = _m(_t(self.params["exit_time"]))
        self.skip_m = {_m(_t(s)) for s in self.params["no_entry_at"]}
        self.reset()

    def reset(self) -> None:
        p = self.params
        self.atr = ATR(p["atr_period"])
        self.ema = EMA(p["ema"]) if p["ema"] else None
        self.rng = random.Random(p["seed"])
        self.day: Optional[date] = None
        self.hi = self.lo = None
        self.traded = False

    def trading_day(self, ts: datetime) -> date:
        """The prop firm's trading day: it starts at 17:00 New York."""
        return ((ts - _EPS).astimezone(self.zone) + timedelta(hours=7)).date()

    def on_bar(self, bar: Bar, state: StrategyState) -> Signal:
        atr = self.atr.update(bar.high, bar.low, bar.close)
        ema = self.ema.update(bar.close) if self.ema is not None else None
        if self.ema is not None and not self.ema.ready:
            ema = None
        inside = _m((bar.ts - _EPS).astimezone(self.zone).time())     # time inside the candle
        closes = _m(bar.ts.astimezone(self.zone).time())              # time the candle closes
        if closes == 0:
            closes = 1440                                             # the 17:00 close ends the day
        day = self.trading_day(bar.ts)
        if day != self.day:
            self.day, self.hi, self.lo, self.traded = day, None, None, False
            if state.position.side is not Side.FLAT:
                return Signal(SignalAction.EXIT, tag=self.name)       # never carried into a new day

        if self.range_start <= inside < self.entry_start:
            self.hi = bar.high if self.hi is None else max(self.hi, bar.high)
            self.lo = bar.low if self.lo is None else min(self.lo, bar.low)

        if state.position.side is not Side.FLAT:
            if closes >= self.exit_m:
                return Signal(SignalAction.EXIT, tag=self.name)
            return Signal.hold()
        if (self.traded or self.hi is None or atr is None
                or not self.entry_start <= inside < self.entry_end or closes in self.skip_m):
            return Signal.hold()
        side = 1 if bar.close > self.hi else -1 if bar.close < self.lo else 0
        if side == 0:
            return Signal.hold()
        if self.ema is not None and (ema is None or (side > 0 and bar.close <= ema)
                                     or (side < 0 and bar.close >= ema)):
            return Signal.hold()
        p = self.params
        if p["mode"] == "long":
            side = 1
        if p["flip"] and self.rng.random() < p["flip"]:
            side = -side
        self.traded = True
        dist = p["atr_stop"] * atr
        action = SignalAction.ENTER_LONG if side > 0 else SignalAction.ENTER_SHORT
        return Signal(action, stop_loss=bar.close - side * dist,
                      take_profit=bar.close + side * p["rr"] * dist, tag=self.name)
