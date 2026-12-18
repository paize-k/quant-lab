"""EMA9 / session-VWAP cross, from the @algo.jan Instagram reel Praise sent
(13 Dec 2026), which automates an @austin.daytrades options strategy.

The reel's rules, in plain terms:

* Indicators: a 9-period EMA of closes, and VWAP anchored to the session with
  source OHLC4 = (open + high + low + close) / 4.
* EMA9 crosses above VWAP: go long ("VWAP crosses below EMA9, take calls").
  EMA9 crosses below VWAP: go short.
* Stop: "if a candle breaks through EMA9" (or -30% on the option premium,
  which has no futures equivalent). No profit target.

Jan's automated version traded MES on 3-minute bars for about two years. We
test it on OANDA index CFDs on 5-minute bid/ask candles (the finest index
data we have).

Parameters:

* ``anchor``: ``"session"`` restarts VWAP at the cash open (``open_time``);
  ``"extended"`` restarts it at the first bar after the previous cash close,
  close to the futures (Globex) session TradingView uses for ES/MES.
* ``exit``: ``"close"`` exits at the next open after a bar closes back through
  EMA9; ``"ema_stop"`` moves the stop to EMA9 every bar (only ever
  tightening), so a wick through EMA9 stops it out.
* ``stop`` (initial, protective, also defines 1R): ``"bar"`` just beyond the
  signal bar's extreme (minus 0.1 bar ATR), or ``"atr"`` 1 bar ATR from the
  close.
* ``max_trades`` a day, entries from ``open_time`` to ``entry_cutoff``, flat
  by ``close_time``. Volume weights are OANDA tick counts; if a bar has no
  volume it gets weight 1.

Baselines: ``flip`` reverses a trade with probability ``flip`` (same bar,
same risk distance; the reversed trade is then managed as a trade against
EMA9, so it usually exits fast); ``sides="long"`` takes long crosses only;
``entry="random"`` ignores the cross and enters on random session bars
(probability ``random_p`` each) on the side EMA9 is of VWAP, with the same
stop and exit. That asks whether the *moment* of the cross matters.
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


class VwapEmaCross(BaseStrategy):
    name = "idx_vwap_ema"
    default_params = {
        "tz": "America/New_York", "open_time": "09:30", "close_time": "16:00", "entry_cutoff": "15:30",
        "ema": 9, "anchor": "session", "exit": "close", "stop": "bar", "stop_buffer_atr": 0.1,
        "max_trades": 1, "atr_period": 14, "sides": "both", "flip": 0.0, "seed": 0,
        "entry": "cross", "random_p": 0.05,
    }

    def validate_params(self) -> None:
        p = self.params
        if p["anchor"] not in ("session", "extended"):
            raise ValueError("anchor must be session or extended")
        if p["exit"] not in ("close", "ema_stop"):
            raise ValueError("exit must be close or ema_stop")
        if p["stop"] not in ("bar", "atr"):
            raise ValueError("stop must be bar or atr")
        if p["entry"] not in ("cross", "random") or not 0.0 < p["random_p"] <= 1.0:
            raise ValueError("entry must be cross or random; random_p in (0, 1]")
        if p["sides"] not in ("both", "long"):
            raise ValueError("sides must be both or long")
        if p["ema"] < 2 or p["max_trades"] < 1 or not 0.0 <= p["flip"] <= 1.0:
            raise ValueError("ema >= 2, max_trades >= 1, flip in [0, 1]")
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
        self.ema = EMA(p["ema"])
        self.atr = Wilder(p["atr_period"])
        self.atr_value: Optional[float] = None
        self.ema_value: Optional[float] = None
        self.prev_close: Optional[float] = None
        self.rng = random.Random(p["seed"])
        self.pv = self.v = 0.0
        self.vwap: Optional[float] = None
        self.prev_diff: Optional[float] = None
        self.day: Optional[date] = None
        self.trades = 0
        self.side = 0
        self.cur_stop: Optional[float] = None
        self.after_close = False                 # extended anchor: already reset after today's close?

    def _local(self, ts: datetime) -> datetime:
        return (ts - _EPS).astimezone(self.zone)

    def _reset_vwap(self) -> None:
        self.pv = self.v = 0.0
        self.vwap = None
        self.prev_diff = None

    def on_bar(self, bar: Bar, state: StrategyState) -> Signal:
        p = self.params
        loc = self._local(bar.ts)
        t = loc.time()
        o, c = _t(p["open_time"]), _t(p["close_time"])
        if loc.date() != self.day:
            self.day = loc.date()
            self.trades = 0
            self.after_close = False
            if p["anchor"] == "session":
                self._reset_vwap()
        if p["anchor"] == "extended" and t >= c and not self.after_close:
            self.after_close = True
            self._reset_vwap()
        if p["anchor"] == "session" and t < o:
            self._reset_vwap()                   # pre-market bars don't count

        tr = bar.high - bar.low
        if self.prev_close is not None:
            tr = max(tr, abs(bar.high - self.prev_close), abs(bar.low - self.prev_close))
        self.atr_value = self.atr.update(tr)
        self.prev_close = bar.close
        self.ema_value = self.ema.update(bar.close)
        w = bar.volume if bar.volume and bar.volume > 0 else 1.0
        self.pv += w * (bar.open + bar.high + bar.low + bar.close) / 4.0
        self.v += w
        self.vwap = self.pv / self.v
        diff = self.ema_value - self.vwap
        prev, self.prev_diff = self.prev_diff, diff
        in_session = o <= t < c

        if state.position.side is not Side.FLAT:
            side = 1 if state.position.side is Side.LONG else -1
            if not in_session or bar.ts.astimezone(self.zone).time() >= c:
                return Signal(SignalAction.EXIT, tag=self.name)
            if p["exit"] == "close":
                if (side > 0 and bar.close < self.ema_value) or (side < 0 and bar.close > self.ema_value):
                    return Signal(SignalAction.EXIT, tag=self.name)
                return Signal.hold()
            new = self.ema_value
            if (side > 0 and new >= bar.close) or (side < 0 and new <= bar.close):
                return Signal(SignalAction.EXIT, tag=self.name)       # already closed through it
            if self.cur_stop is None or (side > 0 and new > self.cur_stop) or (side < 0 and new < self.cur_stop):
                self.cur_stop = new
                return Signal(SignalAction.MODIFY, stop_loss=new, tag=self.name)
            return Signal.hold()

        if (not in_session or t >= _t(p["entry_cutoff"]) or self.trades >= p["max_trades"]
                or prev is None or self.atr_value is None or self.ema.count < p["ema"]):
            return Signal.hold()
        if p["entry"] == "random":
            if self.rng.random() >= p["random_p"] or diff == 0 or (diff < 0 and p["sides"] == "long"):
                return Signal.hold()
            side = 1 if diff > 0 else -1
        elif prev <= 0 < diff:
            side = 1
        elif prev >= 0 > diff and p["sides"] == "both":
            side = -1
        else:
            return Signal.hold()
        if p["stop"] == "bar":
            stop = bar.low - p["stop_buffer_atr"] * self.atr_value if side > 0 else bar.high + p["stop_buffer_atr"] * self.atr_value
        else:
            stop = bar.close - side * self.atr_value
        risk = (bar.close - stop) * side
        if risk <= 0:
            return Signal.hold()
        if p["flip"] and self.rng.random() < p["flip"]:
            side = -side
        self.trades += 1
        self.cur_stop = bar.close - side * risk
        action = SignalAction.ENTER_LONG if side > 0 else SignalAction.ENTER_SHORT
        return Signal(action, stop_loss=bar.close - side * risk, tag=self.name)
