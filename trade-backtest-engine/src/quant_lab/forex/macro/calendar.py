"""Economic calendar: scheduled high-impact releases and fast window checks.

Only *scheduled* events belong here. Their date and time are published weeks
in advance, so blocking trades around them uses no hindsight. Unscheduled
events (an emergency rate cut, a surprise intervention) are deliberately left
out: a backtest that "avoided" them would be cheating.

Times are stored in UTC. US releases are defined in New York time (08:30 ET
for jobs, CPI, retail sales and GDP; 14:00 ET for FOMC statements), so the
UTC time moves by an hour when daylight saving changes; ``et_to_utc`` does
that conversion.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NEW_YORK = ZoneInfo("America/New_York")
UTC = timezone.utc

# US releases tracked by the built-in calendar: name -> (ALFRED series whose
# vintage dates are the past release dates, FRED release id for upcoming
# dates, New York release time)
US_RELEASES: Dict[str, Tuple[str, int, time]] = {
    "Non-farm payrolls": ("PAYEMS", 50, time(8, 30)),
    "CPI": ("CPIAUCSL", 10, time(8, 30)),
    "Retail sales": ("RSAFS", 9, time(8, 30)),
    "GDP": ("GDP", 53, time(8, 30)),
}
FOMC_TIME = time(14, 0)


def et_to_utc(d: date, t: time) -> datetime:
    """A New York wall-clock time on ``d`` as an aware UTC datetime."""
    return datetime.combine(d, t, tzinfo=NEW_YORK).astimezone(UTC)


@dataclass(frozen=True)
class Event:
    ts: datetime          # scheduled release time, UTC
    currency: str         # "USD", "EUR", ...
    name: str
    impact: str = "high"  # "high" | "medium" | "low"

    def __post_init__(self) -> None:
        if self.ts.tzinfo is None:
            raise ValueError("Event.ts must be timezone-aware")


class EventCalendar:
    """A sorted set of events with O(log n) "is there news near t?" checks."""

    def __init__(self, events: Iterable[Event]):
        self.events: List[Event] = sorted(set(events), key=lambda e: (e.ts, e.currency, e.name))
        self._by_ccy: Dict[str, np.ndarray] = {}
        for ccy in {e.currency for e in self.events}:
            self._by_ccy[ccy] = np.array(
                [pd.Timestamp(e.ts).value for e in self.events if e.currency == ccy], dtype=np.int64)

    def __len__(self) -> int:
        return len(self.events)

    @property
    def currencies(self) -> List[str]:
        return sorted(self._by_ccy)

    def filter(self, impact: Sequence[str] = ("high",), names: Optional[Sequence[str]] = None) -> "EventCalendar":
        return EventCalendar(e for e in self.events
                             if e.impact in impact and (names is None or e.name in names))

    def near(self, ts: datetime, currencies: Iterable[str], before: timedelta, after: timedelta) -> bool:
        """True when an event for any of ``currencies`` is scheduled in
        ``[ts - after, ts + before]``: i.e. it is due within ``before`` from now,
        or happened less than ``after`` ago."""
        t = pd.Timestamp(ts).value
        lo, hi = t - _ns(after), t + _ns(before)
        for c in currencies:
            arr = self._by_ccy.get(c)
            if arr is None or not arr.size:
                continue
            i = int(np.searchsorted(arr, lo, side="left"))
            if i < arr.size and arr[i] <= hi:
                return True
        return False

    def next_event(self, ts: datetime, currencies: Iterable[str]) -> Optional[datetime]:
        """The first event strictly after ``ts`` for any of ``currencies``."""
        t, best = pd.Timestamp(ts).value, None
        for c in currencies:
            arr = self._by_ccy.get(c)
            if arr is None:
                continue
            i = int(np.searchsorted(arr, t, side="right"))
            if i < arr.size and (best is None or arr[i] < best):
                best = int(arr[i])
        return None if best is None else pd.Timestamp(best, tz="UTC").to_pydatetime()

    def windows(self, currencies: Iterable[str], before: timedelta, after: timedelta):
        """(start, end) blackout windows, the format ``forex.engine.run_backtest``
        takes as ``news_windows``."""
        cs = set(currencies)
        return [(e.ts - before, e.ts + after) for e in self.events if e.currency in cs]

    # ---- csv ---------------------------------------------------------------
    def to_csv(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["ts_utc", "currency", "name", "impact"])
            for e in self.events:
                w.writerow([e.ts.strftime("%Y-%m-%dT%H:%M:%SZ"), e.currency, e.name, e.impact])

    @classmethod
    def from_csv(cls, path: Path) -> "EventCalendar":
        """Columns ``ts_utc, currency, name, impact``. Any source works (a broker
        calendar export, a hand-made list) as long as the times are UTC."""
        out = []
        with Path(path).open(newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                ts = pd.Timestamp(row["ts_utc"])
                ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
                out.append(Event(ts.to_pydatetime(), row["currency"].strip().upper(), row["name"].strip(),
                                 (row.get("impact") or "high").strip().lower()))
        return cls(out)


def _ns(td: timedelta) -> int:
    return int(td.total_seconds() * 1e9)


def us_release_events(name: str, release_dates: Iterable[date]) -> List[Event]:
    """Events for one of ``US_RELEASES`` from its list of release dates."""
    t = US_RELEASES[name][2]
    return [Event(et_to_utc(d, t), "USD", name, "high") for d in release_dates]


def fomc_events(decision_dates: Iterable[date]) -> List[Event]:
    return [Event(et_to_utc(d, FOMC_TIME), "USD", "FOMC decision", "high") for d in decision_dates]
