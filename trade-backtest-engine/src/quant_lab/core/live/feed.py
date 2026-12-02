"""Market data feeds for the live bot.

A feed hands the bot *closed* bars, one at a time, and reports when it last
heard from the market (``last_update``), which drives the stale-feed breaker.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Callable, Iterable, List, Optional, Sequence

from quant_lab.core.types import Bar


class DataFeed(ABC):
    last_update: Optional[datetime] = None

    def now(self) -> datetime:
        """Current time as this feed sees it (wall clock for live feeds)."""
        return datetime.now(timezone.utc)

    def warmup(self) -> List[Bar]:
        """Recent history to warm the strategy's indicators on start-up."""
        return []

    @abstractmethod
    def next_bar(self) -> Optional[Bar]:
        """The next closed bar, or ``None`` if none is ready yet."""

    @property
    def finished(self) -> bool:
        return False


class ReplayFeed(DataFeed):
    """Replays a list of bars, for paper trading on recorded or synthetic data.

    ``hooks`` run on each bar *before* the bot sees it: pass the paper
    broker's ``on_bar`` so resting orders fill on the bar first, exactly as a
    real broker fills them during the bar before it closes. ``last_update``
    follows the bar clock, so replay never looks stale.
    """

    def __init__(self, bars: Sequence[Bar], warmup_bars: int = 0,
                 hooks: Iterable[Callable[[Bar], None]] = ()) -> None:
        self._warm = list(bars[:warmup_bars])
        self._bars = list(bars[warmup_bars:])
        self._i = 0
        self.hooks = list(hooks)

    def warmup(self) -> List[Bar]:
        return list(self._warm)

    def now(self) -> datetime:
        return self.last_update or (self._bars[0].ts if self._bars else datetime.now(timezone.utc))

    def next_bar(self) -> Optional[Bar]:
        if self._i >= len(self._bars):
            return None
        bar = self._bars[self._i]
        self._i += 1
        for h in self.hooks:
            h(bar)
        self.last_update = bar.ts
        return bar

    @property
    def finished(self) -> bool:
        return self._i >= len(self._bars)


class HookedFeed(DataFeed):
    """Wrap any feed so ``hooks`` see each bar first. Use it to paper trade
    on a *live* data feed: ``HookedFeed(OandaCandleFeed(...), [paper.on_bar])``."""

    def __init__(self, feed: DataFeed, hooks: Iterable[Callable[[Bar], None]]) -> None:
        self.feed, self.hooks = feed, list(hooks)

    @property
    def last_update(self):  # type: ignore[override]
        return self.feed.last_update

    def now(self) -> datetime:
        return self.feed.now()

    @property
    def last_error(self):
        return getattr(self.feed, "last_error", None)

    @property
    def next_due(self):
        return getattr(self.feed, "next_due", None)

    def warmup(self) -> List[Bar]:
        bars = self.feed.warmup()
        for b in bars:          # let the paper broker know the latest prices
            for h in self.hooks:
                h(b)
        return bars

    def next_bar(self) -> Optional[Bar]:
        bar = self.feed.next_bar()
        if bar is not None:
            for h in self.hooks:
                h(bar)
        return bar

    @property
    def finished(self) -> bool:
        return self.feed.finished
