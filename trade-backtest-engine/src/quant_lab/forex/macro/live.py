"""Macro filters for a live bot: load the data files, re-read them when the
daily refresh job replaces them, and say when they are going stale.

Backtests build the filters once from a fixed history. A bot runs for days,
while ``fetch_macro_data.py`` (scheduled daily) rewrites ``data/macro/*.csv``.
``LiveMacro`` checks the files' modification times at most every
``check_every`` and rebuilds the filters when one changed, so the bot never
needs a restart to see new COT reports or calendar dates.

Missing or stale data **fails open**: that filter has no opinion, the trade
is allowed, and a warning is logged (once a day per problem). For a paper
bot that keeps it trading while you notice and fix the refresh; the
dashboard shows the warnings.
"""

from __future__ import annotations

import time as _time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Sequence

import pandas as pd

from quant_lab.forex.macro.calendar import EventCalendar
from quant_lab.forex.macro.cot import CotBook
from quant_lab.forex.macro.dxy import dxy_trend
from quant_lab.forex.macro.filters import CarryFilter, CotFilter, DxyTrendFilter, EventFilter, TradeFilter
from quant_lab.forex.macro.rates import RateBook

FILTER_NAMES = ("carry", "dxy", "cot", "events")


@dataclass
class MacroSettings:
    """The same fixed settings macro_lab.py tested."""
    event_before_minutes: int = 60
    event_after_minutes: int = 60
    carry_max_pay: float = 0.0
    dxy_sma_days: int = 100
    cot_lookback: int = 156
    cot_extreme: float = 0.85


class LiveMacro:
    """Iterate it to get the current filters (``MacroFiltered`` does this on
    every entry signal)."""

    def __init__(self, macro_dir: Path, enabled: Sequence[str] = FILTER_NAMES,
                 settings: Optional[MacroSettings] = None,
                 on_warning: Optional[Callable[[str], None]] = None,
                 rates: Optional[RateBook] = None, check_every: float = 600.0,
                 clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)):
        bad = set(enabled) - set(FILTER_NAMES)
        if bad:
            raise ValueError(f"unknown macro filters {sorted(bad)}; choose from {FILTER_NAMES}")
        self.dir = Path(macro_dir)
        self.enabled = list(enabled)
        self.s = settings or MacroSettings()
        self.on_warning = on_warning or (lambda msg: None)
        self._rates = rates
        self.check_every = check_every
        self.clock = clock
        self._mtimes: Dict[str, float] = {}
        self._checked = -1e18
        self._warned: Dict[str, str] = {}      # problem -> UTC date it was last reported
        self.filters: List[TradeFilter] = []
        self.refresh(force=True)

    # ---- files ---------------------------------------------------------------
    def _files(self) -> Dict[str, Path]:
        return {"events": self.dir / "calendar.csv", "cot": self.dir / "cot_tff.csv", "dxy": self.dir / "dxy.csv",
                "carry": self.dir / "policy_rates_bis.csv"}

    def refresh(self, force: bool = False) -> bool:
        """Rebuild the filters if a data file changed. Returns True if rebuilt."""
        now = _time.monotonic()
        if not force and now - self._checked < self.check_every:
            return False
        self._checked = now
        mtimes = {k: p.stat().st_mtime for k, p in self._files().items() if p.exists()}
        if not force and mtimes == self._mtimes:
            return False
        self._mtimes = mtimes
        self.filters = self._build()
        return True

    def _build(self) -> List[TradeFilter]:
        out: List[TradeFilter] = []
        f = self._files()
        for name in self.enabled:
            try:
                if name == "carry":
                    # the refreshed copy in data/macro if there is one, else the committed file
                    rates = self._rates or RateBook.bis(f["carry"] if f["carry"].exists() else None)
                    out.append(CarryFilter(rates, self.s.carry_max_pay))
                elif name == "events" and f["events"].exists():
                    out.append(EventFilter(EventCalendar.from_csv(f["events"]).filter(("high",)),
                                           self.s.event_before_minutes, self.s.event_after_minutes))
                elif name == "cot" and f["cot"].exists():
                    out.append(CotFilter(CotBook.from_csv(f["cot"], lookback=self.s.cot_lookback),
                                         self.s.cot_extreme))
                elif name == "dxy" and f["dxy"].exists():
                    d = pd.read_csv(f["dxy"], index_col=0)
                    d.index = pd.to_datetime(d.index, utc=True)
                    out.append(DxyTrendFilter(dxy_trend(d.iloc[:, 0], self.s.dxy_sma_days), self.s.dxy_sma_days))
                else:
                    self._warn(f"missing:{name}", f"macro filter '{name}' is off: {f.get(name)} not found "
                                                  f"(run fetch_macro_data.py)")
            except Exception as e:      # a corrupt file must not stop the bot
                self._warn(f"error:{name}", f"macro filter '{name}' is off: {e}")
        return out

    # ---- staleness -----------------------------------------------------------
    def health(self, now: Optional[datetime] = None) -> List[str]:
        """Problems a human should fix, e.g. the refresh job stopped running."""
        now = now or self.clock()
        out = []
        for f in self.filters:
            if isinstance(f, EventFilter):
                nxt = f.calendar.next_event(now, ["USD"])
                if nxt is None or nxt - now > timedelta(days=35):
                    out.append("calendar has no US event in the next 35 days: is the daily refresh running?")
            elif isinstance(f, CotFilter):
                last = max((s.index[-1] for s in f.cot.net.values() if len(s)), default=None)
                if last is None or now - last.to_pydatetime() > timedelta(days=14):
                    out.append(f"latest usable COT report is from {last:%Y-%m-%d}" if last is not None
                               else "no COT data")
            elif isinstance(f, DxyTrendFilter):
                last = f.trend.series.index[-1] if len(f.trend) else None
                if last is None or now - last.to_pydatetime() > timedelta(days=4):
                    out.append("dollar index data is more than 4 days old")
            elif isinstance(f, CarryFilter):
                last = max((p.series.index[-1] for p in f.rates.rates.values()), default=None)
                if last is None or now - last.to_pydatetime() > timedelta(days=75):
                    out.append("interest rates are more than 75 days old: is the daily refresh running?")
        return out

    def check_health(self) -> None:
        for msg in self.health():
            self._warn(f"stale:{msg}", msg)

    def _warn(self, key: str, msg: str) -> None:
        today = self.clock().strftime("%Y-%m-%d")
        if self._warned.get(key) != today:
            self._warned[key] = today
            self.on_warning(msg)

    # ---- the MacroFiltered interface --------------------------------------
    def __iter__(self) -> Iterator[TradeFilter]:
        self.refresh()
        self.check_health()
        return iter(list(self.filters))

    def on_bar(self, bar) -> None:
        """Feed hook: pick up refreshed files and report stale data even on
        days without an entry signal."""
        self.refresh()
        self.check_health()

    def describe(self) -> str:
        return ", ".join(f.name for f in self.filters) or "none"
