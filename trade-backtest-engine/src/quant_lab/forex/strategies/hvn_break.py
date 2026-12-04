"""High-volume-node (HVN) failed break for index CFDs: the free half of the
"Orderflow Sniper" idea from Praise's TikTok (3 Dec 2026).

The full idea shorts (or buys) when price pokes through a high-volume node,
a big aggressive order gets absorbed by a resting limit wall, and price
snaps back. The absorption and the wall need tick-by-tick trades and the
order book (paid data). This class tests the part we can see in candles:
**does a rejection candle at an HVN predict the next move better than the
same candle at a random price?** If not, the order-flow layer would have to
carry all of the edge on its own.

Volume profile (``profile``):

* ``"prev"``: the previous cash session's profile (fixed for the day).
* ``"developing"``: today's session so far, rebuilt from bars that have
  already closed (needs ``min_dev_bars`` bars first).
* ``"random"``: a baseline. ``top_k`` prices drawn uniformly inside the
  previous session's high-low range, using ``seed``. Same entry rules.

Each bar's volume (OANDA tick count) is spread evenly over the price bins
its high-low range touched, the usual approximation when only candles are
available. Bin size = daily ATR / ``bins_per_atr``. The profile is smoothed
(Gaussian, ``smooth`` bins) and its local maxima are HVNs; the ``top_k``
biggest, at least ``min_sep_bins`` apart, become the day's levels.

Entry, on the close of a 5-minute bar inside the cash session (before
``entry_cutoff``), for any level ``L`` not yet traded today:

* **Short** (failed break up): the previous bar closed below ``L``, this bar's
  high went above ``L`` but it closed back below, and its upper wick is at
  least ``wick_frac`` of its range.
* **Long** (failed break down): the mirror image.

Market order at the next bar's open. Stop beyond the wick plus
``stop_buffer_atr`` x ATR (never closer than ``min_stop_atr`` x ATR), target
``rr`` x the stop distance. At most ``max_trades`` a day, flat by the close.
``flip`` / ``seed`` mirror the direction for coin-flip baselines.
"""

from __future__ import annotations

import math
import random
from datetime import date, datetime, time, timedelta
from typing import Dict, List, Optional

import numpy as np

from quant_lab.core.indicators import Wilder
from quant_lab.core.strategy import BaseStrategy, StrategyState
from quant_lab.core.types import Bar, Side, Signal, SignalAction

_EPS = timedelta(seconds=1)


def _t(s: str) -> time:
    h, m = s.split(":")
    return time(int(h), int(m))


def _gauss(v: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0 or v.size < 3:
        return v.astype(float)
    r = int(math.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    return np.convolve(np.pad(v.astype(float), r, mode="constant"), k, mode="valid")


def _spread(vol: Dict[int, float], lo: float, hi: float, v: float, bin_size: float) -> None:
    """Add volume ``v`` spread evenly over the bins between ``lo`` and ``hi``."""
    a, b = int(math.floor(lo / bin_size)), int(math.floor(hi / bin_size))
    share = v / (b - a + 1)
    for k in range(a, b + 1):
        vol[k] = vol.get(k, 0.0) + share


def hvn_levels(vol: Dict[int, float], bin_size: float, top_k: int, min_sep_bins: int = 5,
               smooth: float = 1.5) -> List[float]:
    """Prices of the ``top_k`` biggest local maxima of a binned volume profile.

    ``vol`` maps integer bin index (price // bin_size) to volume. Peaks closer
    than ``min_sep_bins`` to a bigger one are dropped. Returned prices are bin
    centres, sorted ascending."""
    if not vol:
        return []
    lo, hi = min(vol), max(vol)
    v = np.zeros(hi - lo + 1)
    for b, x in vol.items():
        v[b - lo] += x
    s = _gauss(v, smooth)
    n = s.size
    peaks = [i for i in range(n)
             if s[i] > 0 and (i == 0 or s[i] >= s[i - 1]) and (i == n - 1 or s[i] > s[i + 1])]
    peaks.sort(key=lambda i: -s[i])
    keep: List[int] = []
    for i in peaks:
        if all(abs(i - j) >= min_sep_bins for j in keep):
            keep.append(i)
        if len(keep) == top_k:
            break
    return sorted((lo + i + 0.5) * bin_size for i in keep)


class HVNFailedBreak(BaseStrategy):
    name = "idx_hvn_break"
    default_params = {
        "tz": "America/New_York", "open_time": "09:30", "close_time": "16:00", "entry_cutoff": "15:00",
        "profile": "prev", "bins_per_atr": 50, "top_k": 3, "min_sep_bins": 5, "smooth": 1.5,
        "min_dev_bars": 12, "wick_frac": 0.5, "stop_buffer_atr": 0.02, "min_stop_atr": 0.03,
        "rr": 2.0, "max_trades": 2, "atr_period": 14, "flip": 0.0, "seed": 0,
    }

    def validate_params(self) -> None:
        p = self.params
        if p["profile"] not in ("prev", "developing", "random"):
            raise ValueError("profile must be prev, developing or random")
        if p["top_k"] < 1 or p["bins_per_atr"] <= 0 or p["rr"] <= 0 or p["max_trades"] < 1:
            raise ValueError("top_k, bins_per_atr, rr and max_trades must be positive")
        if not 0.0 <= p["wick_frac"] < 1.0:
            raise ValueError("wick_frac must be in [0, 1)")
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
        self.rng = random.Random(p["seed"])            # direction flips
        self.lvl_rng = random.Random(p["seed"] + 7919)  # random-level baseline
        self.day: Optional[date] = None
        self.sess_hi = self.sess_lo = self.sess_close = self.prev_close = None
        self.prev_vol: Dict[int, float] = {}
        self.prev_hlv: list = []
        self.hlv: list = []
        self.prev_bin: Optional[float] = None
        self.prev_range: Optional[tuple] = None
        self.vol: Dict[int, float] = {}
        self.bin: Optional[float] = None
        self.sess_bars = 0
        self.levels: List[float] = []
        self.used: set = set()
        self.trades = 0
        self.last_close: Optional[float] = None

    # ---------------------------------------------------------- helpers
    def _local(self, ts: datetime) -> datetime:
        return (ts - _EPS).astimezone(self.zone)

    def _roll_day(self, d: date) -> None:
        p = self.params
        if self.sess_hi is not None:
            tr = self.sess_hi - self.sess_lo
            if self.prev_close is not None:
                tr = max(tr, abs(self.sess_hi - self.prev_close), abs(self.sess_lo - self.prev_close))
            self.atr_value = self.atr.update(tr)
            self.prev_close = self.sess_close
            self.prev_hlv, self.prev_range = self.hlv, (self.sess_lo, self.sess_hi)
        self.day = d
        self.sess_hi = self.sess_lo = self.sess_close = None
        self.vol = {}
        self.hlv = []
        self.bin = self.atr_value / p["bins_per_atr"] if self.atr_value else None
        self.sess_bars = 0
        self.used = set()
        self.trades = 0
        self.last_close = None
        self.levels = []
        if self.atr_value is None or self.prev_range is None:
            return
        if p["profile"] == "prev":
            self.prev_bin = self.bin
            self.prev_vol = {}
            for lo, hi, v in self.prev_hlv:
                _spread(self.prev_vol, lo, hi, v, self.bin)
            self.levels = hvn_levels(self.prev_vol, self.prev_bin, p["top_k"], p["min_sep_bins"], p["smooth"])
        elif p["profile"] == "random":
            lo, hi = self.prev_range
            self.levels = sorted(self.lvl_rng.uniform(lo, hi) for _ in range(p["top_k"]))

    def _add_volume(self, bar: Bar) -> None:
        v = bar.volume or 1.0
        self.hlv.append((bar.low, bar.high, v))
        if self.bin:
            _spread(self.vol, bar.low, bar.high, v, self.bin)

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
        in_session = _t(p["open_time"]) <= t < c
        if not in_session:
            if state.position.side is not Side.FLAT:
                return Signal(SignalAction.EXIT, tag=self.name)
            return Signal.hold()

        # levels for this bar come only from bars that closed before it
        if p["profile"] == "developing":
            self.levels = (hvn_levels(self.vol, self.bin, p["top_k"], p["min_sep_bins"], p["smooth"])
                           if self.bin and self.sess_bars >= p["min_dev_bars"] else [])
        prev_close = self.last_close
        self.sess_hi = bar.high if self.sess_hi is None else max(self.sess_hi, bar.high)
        self.sess_lo = bar.low if self.sess_lo is None else min(self.sess_lo, bar.low)
        self.sess_close = self.last_close = bar.close
        self._add_volume(bar)
        self.sess_bars += 1

        if state.position.side is not Side.FLAT:
            if bar.ts.astimezone(self.zone).time() >= c:
                return Signal(SignalAction.EXIT, tag=self.name)
            return Signal.hold()
        if (t >= _t(p["entry_cutoff"]) or self.trades >= p["max_trades"] or prev_close is None
                or self.atr_value is None):
            return Signal.hold()

        rng = bar.high - bar.low
        if rng <= 0:
            return Signal.hold()
        body_hi, body_lo = max(bar.open, bar.close), min(bar.open, bar.close)
        for lvl in self.levels:
            key = round(lvl, 6)
            if key in self.used:
                continue
            if prev_close < lvl < bar.high and bar.close < lvl and (bar.high - body_hi) >= p["wick_frac"] * rng:
                self.used.add(key)
                return self._enter(-1, bar)
            if prev_close > lvl > bar.low and bar.close > lvl and (body_lo - bar.low) >= p["wick_frac"] * rng:
                self.used.add(key)
                return self._enter(+1, bar)
        return Signal.hold()

    def _enter(self, side: int, bar: Bar) -> Signal:
        p = self.params
        if p["flip"] and self.rng.random() < p["flip"]:
            side = -side
        ref = bar.close
        buf = p["stop_buffer_atr"] * self.atr_value
        dist = (bar.high + buf - ref) if side < 0 else (ref - bar.low + buf)
        dist = max(dist, p["min_stop_atr"] * self.atr_value)
        self.trades += 1
        action = SignalAction.ENTER_LONG if side > 0 else SignalAction.ENTER_SHORT
        return Signal(action, stop_loss=ref - side * dist, take_profit=ref + side * p["rr"] * dist, tag=self.name)
