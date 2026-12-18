"""Three beginner "smart money" setups for index CFDs (and gold), from the
experttradingschool TikTok Praise sent (transcribed 13 Dec 2026). All three
aim for at least 2R.

``setup="sweep"``: **liquidity sweep reversal.** A bar trades through a
level where stops sit (the previous session's low, or the last confirmed
swing low) and then *closes back above it*. Buy at that close; stop just
beyond the sweep bar's low; target ``rr`` x risk. Shorts mirror it at highs.
``level`` picks the level: ``"pd"`` (previous session high/low) or ``"swing"``
(last confirmed swing, ``pivot`` bars each side).

``setup="zone"``: **supply and demand.** An *impulse* bar (range at least
``impulse_atr`` x bar ATR, closing in its direction) breaks the last swing
high: that is a break of structure. The *zone* is the ``base`` bars just
before the impulse (their high to low): where the orders that launched it
sat. Wait up to ``max_wait`` bars for price to come back into the zone and
print a confirmation candle there (bullish engulfing, or a hammer whose
lower wick is at least twice its body). Buy at its close; stop just below
the zone; target ``rr`` x risk. The zone dies if a bar closes below it.

``setup="retest"``: **break and retest.** A *level* is a swing high touched
by at least ``touches`` swing highs within ``tol_atr`` x ATR of each other
in the last ``lookback`` bars. A close above it is the break. Within
``max_wait`` bars, a bar that dips back to the level (low within ``tol_atr``
x ATR of it) and closes above it is the retest: buy at its close; stop just
below that bar's low; target ``rr`` x risk.

Swings are fractals: bar ``i`` is a swing high if its high is the highest of
``i-pivot .. i+pivot``; it is only known ``pivot`` bars later, so nothing peeks
ahead. Swings and levels are tracked on every bar (overnight too), but trades
are taken only inside the cash session, before ``entry_cutoff``, at most
``max_trades`` a day, one at a time, and closed by the session close. Every
entry is a market order at the next bar's open (the signal bar's close is the
reference for stop and target).

Baselines: ``flip`` reverses a trade with probability ``flip`` (same bar, same
risk and reward distances, mirrored); ``sides="long"`` keeps long setups only.
"""

from __future__ import annotations

import random
from datetime import date, datetime, time, timedelta
from typing import List, Optional

from quant_lab.core.indicators import Wilder
from quant_lab.core.strategy import BaseStrategy, StrategyState
from quant_lab.core.types import Bar, Side, Signal, SignalAction

_EPS = timedelta(seconds=1)


def _t(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def bullish_confirmation(prev: Bar, bar: Bar) -> bool:
    """Bullish engulfing, or a hammer (long lower wick, close in the top third)."""
    body = abs(bar.close - bar.open)
    rng = bar.high - bar.low
    engulf = prev.close < prev.open and bar.close > bar.open and bar.close >= prev.open and bar.open <= prev.close
    lower = min(bar.open, bar.close) - bar.low
    hammer = rng > 0 and lower >= 2 * body and (bar.close - bar.low) >= 2 / 3 * rng
    return engulf or hammer


def bearish_confirmation(prev: Bar, bar: Bar) -> bool:
    body = abs(bar.close - bar.open)
    rng = bar.high - bar.low
    engulf = prev.close > prev.open and bar.close < bar.open and bar.close <= prev.open and bar.open >= prev.close
    upper = bar.high - max(bar.open, bar.close)
    star = rng > 0 and upper >= 2 * body and (bar.high - bar.close) >= 2 / 3 * rng
    return engulf or star


class SmcSetups(BaseStrategy):
    name = "idx_smc"
    default_params = {
        "tz": "America/New_York", "open_time": "09:30", "close_time": "16:00", "entry_cutoff": "15:00",
        "setup": "sweep", "level": "pd", "pivot": 3, "rr": 2.0, "stop_buffer_atr": 0.1,
        "impulse_atr": 2.0, "base": 2, "max_wait": 36, "lookback": 96, "touches": 2, "tol_atr": 0.25,
        "max_trades": 3, "atr_period": 14, "sides": "both", "flip": 0.0, "seed": 0,
    }

    def validate_params(self) -> None:
        p = self.params
        if p["setup"] not in ("sweep", "zone", "retest"):
            raise ValueError("setup must be sweep, zone or retest")
        if p["level"] not in ("pd", "swing"):
            raise ValueError("level must be pd or swing")
        if p["sides"] not in ("both", "long"):
            raise ValueError("sides must be both or long")
        if p["rr"] <= 0 or p["pivot"] < 1 or p["base"] < 1 or p["max_wait"] < 1 or p["touches"] < 2:
            raise ValueError("rr > 0, pivot/base/max_wait >= 1, touches >= 2")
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
        self.prev_bar_close: Optional[float] = None
        self.rng = random.Random(p["seed"])
        self.n = 0
        self.bars: List[Bar] = []                  # recent bars (for swings, bases, confirmations)
        self.swing_highs: List[tuple] = []         # (bar index, price)
        self.swing_lows: List[tuple] = []
        self.day: Optional[date] = None
        self.sess_hi = self.sess_lo = None
        self.pd_hi = self.pd_lo = None             # previous session's high / low
        self.used: set = set()                     # levels already swept / broken
        self.zones: List[dict] = []                # armed demand (+1) / supply (-1) zones
        self.breaks: List[dict] = []               # broken levels waiting for a retest
        self.trades = 0

    # ---------------------------------------------------------- helpers
    def _local(self, ts: datetime) -> datetime:
        return (ts - _EPS).astimezone(self.zone)

    def _roll_day(self, d: date) -> None:
        if self.sess_hi is not None:
            self.pd_hi, self.pd_lo = self.sess_hi, self.sess_lo
            self.used = {u for u in self.used if u[0] != "pd"}
        self.sess_hi = self.sess_lo = None
        self.day = d
        self.trades = 0

    def _keep(self) -> int:
        p = self.params
        return max(p["lookback"], 2 * p["pivot"] + 1, p["base"] + 2) + 2

    def _confirm_swings(self) -> None:
        k = self.params["pivot"]
        if len(self.bars) < 2 * k + 1:
            return
        win = self.bars[-(2 * k + 1):]
        mid = win[k]
        i = self.n - 1 - k
        if mid.high == max(b.high for b in win) and [b.high for b in win].index(mid.high) == k:
            self.swing_highs.append((i, mid.high))
        if mid.low == min(b.low for b in win) and [b.low for b in win].index(mid.low) == k:
            self.swing_lows.append((i, mid.low))
        lo = self.n - self.params["lookback"] - 2 * k
        self.swing_highs = [s for s in self.swing_highs if s[0] >= lo][-50:]
        self.swing_lows = [s for s in self.swing_lows if s[0] >= lo][-50:]

    def _signal(self, side: int, ref: float, stop: float) -> Signal:
        p = self.params
        risk = (ref - stop) * side
        if risk <= 0:
            return Signal.hold()
        if p["flip"] and self.rng.random() < p["flip"]:
            side = -side
        self.trades += 1
        action = SignalAction.ENTER_LONG if side > 0 else SignalAction.ENTER_SHORT
        return Signal(action, stop_loss=ref - side * risk, take_profit=ref + side * p["rr"] * risk, tag=self.name)

    # ------------------------------------------------------- the setups
    def _sweep(self, bar: Bar) -> List[tuple]:
        """Candidate (side, stop) pairs for a sweep-and-close-back on this bar."""
        p, a = self.params, self.atr_value
        out = []
        if p["level"] == "pd":
            lows = [("pd", "lo", self.pd_lo)] if self.pd_lo is not None else []
            highs = [("pd", "hi", self.pd_hi)] if self.pd_hi is not None else []
        else:
            lows = [("sw", i, x) for i, x in self.swing_lows[-1:]]
            highs = [("sw", i, x) for i, x in self.swing_highs[-1:]]
        for kind, key, lvl in lows:
            if (kind, key, lvl) not in self.used and bar.low < lvl < bar.close:
                self.used.add((kind, key, lvl))
                out.append((+1, bar.low - p["stop_buffer_atr"] * a))
        for kind, key, lvl in highs:
            if (kind, key, lvl) not in self.used and bar.close < lvl < bar.high:
                self.used.add((kind, key, lvl))
                out.append((-1, bar.high + p["stop_buffer_atr"] * a))
        return out

    def _zone(self, bar: Bar) -> List[tuple]:
        p, a = self.params, self.atr_value
        prev = self.bars[-2] if len(self.bars) >= 2 else None
        out = []
        # 1. manage armed zones: entry on a confirmation candle inside the zone
        keep = []
        for z in self.zones:
            if self.n - z["born"] > p["max_wait"]:
                continue
            s = z["side"]
            if (s > 0 and bar.close < z["lo"]) or (s < 0 and bar.close > z["hi"]):
                continue                                         # closed through the zone: dead
            touched = bar.low <= z["hi"] if s > 0 else bar.high >= z["lo"]
            ok = prev is not None and (bullish_confirmation(prev, bar) if s > 0 else bearish_confirmation(prev, bar))
            if self.n > z["born"] and touched and ok:
                stop = z["lo"] - p["stop_buffer_atr"] * a if s > 0 else z["hi"] + p["stop_buffer_atr"] * a
                out.append((s, stop))
                continue                                         # one trade per zone
            keep.append(z)
        self.zones = keep
        # 2. new zone: impulse bar breaking the last swing
        rng = bar.high - bar.low
        if len(self.bars) > p["base"] and rng >= p["impulse_atr"] * a:
            base = self.bars[-1 - p["base"]:-1]
            hi, lo = max(b.high for b in base), min(b.low for b in base)
            pc = self.bars[-2].close
            if bar.close > bar.open and self.swing_highs and pc <= self.swing_highs[-1][1] < bar.close:
                key = ("z", self.swing_highs[-1][0], +1)
                if key not in self.used:
                    self.used.add(key)
                    self.zones.append({"side": +1, "hi": hi, "lo": lo, "born": self.n})
            if bar.close < bar.open and self.swing_lows and pc >= self.swing_lows[-1][1] > bar.close:
                key = ("z", self.swing_lows[-1][0], -1)
                if key not in self.used:
                    self.used.add(key)
                    self.zones.append({"side": -1, "hi": hi, "lo": lo, "born": self.n})
        return out

    def _levels(self, swings: List[tuple]) -> List[tuple]:
        """Swing prices touched at least ``touches`` times within the lookback."""
        p, tol = self.params, self.params["tol_atr"] * self.atr_value
        recent = [s for s in swings if s[0] >= self.n - p["lookback"]]
        out = []
        for i, x in recent:
            near = [s for s in recent if abs(s[1] - x) <= tol]
            if len(near) >= p["touches"] and i == max(s[0] for s in near):
                out.append((i, max(s[1] for s in near) if swings is self.swing_highs else min(s[1] for s in near)))
        return out

    def _retest(self, bar: Bar) -> List[tuple]:
        p, a = self.params, self.atr_value
        tol = p["tol_atr"] * a
        out, keep = [], []
        for b in self.breaks:
            if self.n - b["born"] > p["max_wait"]:
                continue
            s, lvl = b["side"], b["level"]
            if (s > 0 and bar.close < lvl - tol) or (s < 0 and bar.close > lvl + tol):
                continue                                         # failed break
            if self.n > b["born"] and ((s > 0 and bar.low <= lvl + tol and bar.close > lvl)
                                       or (s < 0 and bar.high >= lvl - tol and bar.close < lvl)):
                out.append((s, bar.low - p["stop_buffer_atr"] * a if s > 0 else bar.high + p["stop_buffer_atr"] * a))
                continue
            keep.append(b)
        self.breaks = keep
        prev_close = self.bars[-2].close if len(self.bars) >= 2 else None
        if prev_close is None:
            return out
        for i, lvl in self._levels(self.swing_highs):
            key = ("r", i, +1)
            if key not in self.used and prev_close <= lvl < bar.close:
                self.used.add(key)
                self.breaks.append({"side": +1, "level": lvl, "born": self.n})
        for i, lvl in self._levels(self.swing_lows):
            key = ("r", i, -1)
            if key not in self.used and prev_close >= lvl > bar.close:
                self.used.add(key)
                self.breaks.append({"side": -1, "level": lvl, "born": self.n})
        return out

    # ------------------------------------------------------------- core
    def on_bar(self, bar: Bar, state: StrategyState) -> Signal:
        p = self.params
        loc = self._local(bar.ts)
        if loc.date() != self.day:
            self._roll_day(loc.date())
        t = loc.time()
        o, c = _t(p["open_time"]), _t(p["close_time"])
        in_session = o <= t < c

        tr = bar.high - bar.low
        if self.prev_bar_close is not None:
            tr = max(tr, abs(bar.high - self.prev_bar_close), abs(bar.low - self.prev_bar_close))
        self.atr_value = self.atr.update(tr)
        self.prev_bar_close = bar.close
        self.n += 1
        self.bars.append(bar)
        if len(self.bars) > self._keep():
            self.bars = self.bars[-self._keep():]
        if in_session:
            self.sess_hi = bar.high if self.sess_hi is None else max(self.sess_hi, bar.high)
            self.sess_lo = bar.low if self.sess_lo is None else min(self.sess_lo, bar.low)
        if self.atr_value is None:
            self._confirm_swings()
            return Signal.hold()

        # the setups see this bar before it can become a swing itself
        if p["setup"] == "sweep":
            cands = self._sweep(bar)
        elif p["setup"] == "zone":
            cands = self._zone(bar)
        else:
            cands = self._retest(bar)
        self._confirm_swings()

        if state.position.side is not Side.FLAT:
            if not in_session or bar.ts.astimezone(self.zone).time() >= c:
                return Signal(SignalAction.EXIT, tag=self.name)
            return Signal.hold()
        if not in_session or t >= _t(p["entry_cutoff"]) or self.trades >= p["max_trades"]:
            return Signal.hold()
        if p["sides"] == "long":
            cands = [x for x in cands if x[0] > 0]
        if not cands:
            return Signal.hold()
        side, stop = cands[0]
        return self._signal(side, bar.close, stop)
