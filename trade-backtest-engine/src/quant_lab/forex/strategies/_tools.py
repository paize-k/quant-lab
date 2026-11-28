"""Helpers for the forex strategies: UTC session clock, a higher-timeframe
bar aggregator and a Hurst exponent estimate (forex-only)."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Deque, Optional, Sequence

_EPS = timedelta(seconds=1)


def bar_time(ts: datetime) -> time:
    """UTC time-of-day *inside* the bar (one second before its close), so a
    bar closing at 07:00 counts as the last Asian bar."""
    from datetime import timezone
    return (ts.astimezone(timezone.utc) - _EPS).time()


def bar_date(ts: datetime) -> date:
    from datetime import timezone
    return (ts.astimezone(timezone.utc) - _EPS).date()


def in_hours(ts: datetime, start: time, end: time) -> bool:
    t = bar_time(ts)
    return start <= t < end if start < end else (t >= start or t < end)


@dataclass
class HTFBar:
    end: datetime
    open: float
    high: float
    low: float
    close: float


class HTFAggregator:
    """Builds higher-timeframe bars (e.g. 4H) from lower-timeframe closed bars.

    ``update`` returns the HTF bar only on the LTF bar that *completes* it
    (its close time lands on the HTF boundary). Until then the strategy keeps
    using the previous completed HTF bar, so nothing from an unfinished HTF
    bar leaks into decisions.
    """

    def __init__(self, minutes: int) -> None:
        if minutes <= 0 or (24 * 60) % minutes:
            raise ValueError("HTF minutes must divide a day, e.g. 60, 240, 1440")
        self.seconds = minutes * 60
        self._cur: Optional[HTFBar] = None
        self._bucket: Optional[int] = None

    def _bucket_of(self, ts: datetime) -> int:
        epoch = int(ts.timestamp())
        return -(-epoch // self.seconds)  # ceil: close-labelled buckets

    def update(self, ts: datetime, o: float, h: float, l: float, c: float) -> Optional[HTFBar]:
        b = self._bucket_of(ts)
        done: Optional[HTFBar] = None
        if self._bucket is not None and b != self._bucket and self._cur is not None:
            done = self._cur  # data gap: previous bucket ended without a boundary bar
            self._cur = None
        if self._cur is None:
            self._cur = HTFBar(ts, o, h, l, c)
        else:
            cur = self._cur
            self._cur = HTFBar(ts, cur.open, max(cur.high, h), min(cur.low, l), c)
        self._bucket = b
        if int(ts.timestamp()) % self.seconds == 0:
            done, self._cur = self._cur, None
        return done


def hurst_exponent(values: Sequence[float], max_lag: int = 20) -> Optional[float]:
    """Hurst exponent from how the spread of lagged differences grows.

    For a series x, std(x[t+lag] - x[t]) ~ lag ** H. Fit H as the slope of
    log(std) on log(lag). H ~ 0.5 is a random walk, H > 0.5 trends
    (persistent: moves tend to be followed by moves the same way), H < 0.5
    mean-reverts. A constant drift alone does not raise H, because the
    differences are de-meaned. Pass log prices.
    """
    x = list(values)
    lags = [k for k in range(2, max_lag + 1) if k < len(x) - 1]
    if len(lags) < 3:
        return None
    pts = []
    for k in lags:
        diffs = [x[i + k] - x[i] for i in range(len(x) - k)]
        m = sum(diffs) / len(diffs)
        sd = math.sqrt(sum((d - m) ** 2 for d in diffs) / len(diffs))
        if sd > 0:
            pts.append((math.log(k), math.log(sd)))
    if len(pts) < 3:
        return None
    mx = sum(p[0] for p in pts) / len(pts)
    my = sum(p[1] for p in pts) / len(pts)
    num = sum((a - mx) * (b - my) for a, b in pts)
    den = sum((a - mx) ** 2 for a, _ in pts)
    return num / den if den else None


class RollingHurst:
    def __init__(self, window: int = 100, max_lag: int = 20) -> None:
        self._win: Deque[float] = deque(maxlen=window)
        self.max_lag = max_lag
        self.value: Optional[float] = None

    def update(self, price: float) -> Optional[float]:
        self._win.append(math.log(price))
        self.value = hurst_exponent(self._win, self.max_lag) if len(self._win) == self._win.maxlen else None
        return self.value


class SessionPercentile:
    """Percentile rank of a value against the *same time of day* on the last
    ``days`` days.

    A plain rolling percentile over intraday bars mixes quiet Asian bars with
    busy London/NY bars, so an Asian bar almost always looks "quiet". Here
    each UTC time-of-day slot (e.g. 02:15) keeps its own history, so the rank
    answers "is tonight quieter than a normal night at this hour?".
    Returns ``None`` until a slot has ``min_days`` prior values, then ranks
    against up to ``days`` of them. The current value is ranked before it is
    stored, so there is no look-ahead.
    """

    def __init__(self, days: int = 20, min_days: int = 5) -> None:
        if not (2 <= min_days <= days):
            raise ValueError("need 2 <= min_days <= days")
        self.days, self.min_days = days, min_days
        self._slots: dict = {}
        self.value: Optional[float] = None

    def update(self, ts: datetime, x: float) -> Optional[float]:
        hist: Deque[float] = self._slots.setdefault(bar_time(ts), deque(maxlen=self.days))
        self.value = sum(v < x for v in hist) / len(hist) if len(hist) >= self.min_days else None
        hist.append(x)
        return self.value
