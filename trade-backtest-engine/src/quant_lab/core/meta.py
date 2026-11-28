"""Meta-strategy plumbing shared by the futures and forex hybrids.

A meta-strategy owns several sub-strategies and decides, bar by bar, which
of them may open a new trade. The rules it enforces:

* Every sub-strategy sees every bar, so its indicators stay warm even while
  it is not allowed to trade.
* The sub-strategy that opened the current position keeps managing it
  (trailing stops, exits) even if the regime changes; the others are shown a
  flat position so they don't try to manage a trade that isn't theirs.
* Only while flat, entries are accepted from the names ``candidates()``
  returns, in priority order. The winning signal is tagged
  ``"<meta name>:<sub name>"`` so the trade log shows who traded.
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import replace
from typing import Dict, Optional, Sequence

from quant_lab.core.strategy import BaseStrategy, StrategyState
from quant_lab.core.types import Bar, Position, Signal, SignalAction


class MetaStrategy(BaseStrategy):
    name = "meta"

    def __init__(self, **params) -> None:
        super().__init__(**params)
        self.reset()

    @property
    def max_history(self):
        return 2

    @abstractmethod
    def build_subs(self) -> Dict[str, BaseStrategy]:
        """Fresh sub-strategy instances, keyed by short name."""

    @abstractmethod
    def candidates(self, bar: Bar, state: StrategyState) -> Sequence[str]:
        """Update regime state for ``bar`` and return which subs may enter,
        best first. Return ``()`` to block new entries."""

    def reset(self) -> None:
        self.subs: Dict[str, BaseStrategy] = self.build_subs()
        self.owner: Optional[str] = None
        self.pending_owner: Optional[str] = None
        self.regime: str = ""

    def on_bar(self, bar: Bar, state: StrategyState) -> Signal:
        allowed = tuple(self.candidates(bar, state))
        flat = state.position.is_flat
        if flat:
            self.owner = None
        elif self.owner is None:
            self.owner = self.pending_owner
        self.pending_owner = None

        flat_state = StrategyState(equity=state.equity, position=Position(), history=state.history,
                                   scratch=state.scratch, bar_index=state.bar_index)
        signals = {name: sub.on_bar(bar, state if name == self.owner else flat_state)
                   for name, sub in self.subs.items()}

        if not flat:
            if self.owner is not None:
                sig = signals[self.owner]
                if sig.action in (SignalAction.EXIT, SignalAction.MODIFY):
                    return replace(sig, tag=f"{self.name}:{self.owner}")
            return Signal.hold()

        for name in allowed:
            sig = signals[name]
            if sig.is_entry:
                self.pending_owner = name
                return replace(sig, tag=f"{self.name}:{name}", meta={**sig.meta, "regime": self.regime})
        return Signal.hold()
