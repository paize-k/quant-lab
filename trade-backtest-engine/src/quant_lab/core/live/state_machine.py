"""The bot's position lifecycle as an explicit finite-state machine.

Every state change goes through ``transition``. An illegal move (say,
IN_POSITION straight to ENTRY_PENDING, which would mean stacking a second
entry on an open trade) raises instead of silently happening. Each change is
written to SQLite before the bot acts on it, so after a crash the bot knows
exactly which step it was in.

    STARTING -> RECONCILING -> FLAT <-> ENTRY_PENDING -> IN_POSITION -> EXITING -> FLAT
                    |                                                      |
                    +------------------> HALTED (needs a human) <----------+

Circuit breakers are *not* states: a daily-loss lockout blocks new entries
while an open position keeps its server-side stop, so it is a flag on top
of whichever state the position is in.
"""

from __future__ import annotations

from enum import Enum
from typing import Callable, Dict, FrozenSet, Optional


class BotState(str, Enum):
    STARTING = "starting"
    RECONCILING = "reconciling"
    FLAT = "flat"
    ENTRY_PENDING = "entry_pending"
    IN_POSITION = "in_position"
    EXITING = "exiting"
    HALTED = "halted"
    STOPPED = "stopped"


S = BotState
ALLOWED: Dict[BotState, FrozenSet[BotState]] = {
    S.STARTING: frozenset({S.RECONCILING, S.HALTED, S.STOPPED}),
    S.RECONCILING: frozenset({S.FLAT, S.ENTRY_PENDING, S.IN_POSITION, S.EXITING, S.HALTED, S.STOPPED}),
    S.FLAT: frozenset({S.ENTRY_PENDING, S.HALTED, S.STOPPED}),
    S.ENTRY_PENDING: frozenset({S.IN_POSITION, S.FLAT, S.EXITING, S.HALTED, S.STOPPED}),
    S.IN_POSITION: frozenset({S.EXITING, S.FLAT, S.HALTED, S.STOPPED}),
    S.EXITING: frozenset({S.FLAT, S.HALTED, S.STOPPED}),
    S.HALTED: frozenset({S.STOPPED}),
    S.STOPPED: frozenset({S.STARTING}),
}


class IllegalTransition(RuntimeError):
    pass


class StateMachine:
    def __init__(self, state: BotState = BotState.STARTING,
                 on_change: Optional[Callable[[BotState, BotState, str], None]] = None) -> None:
        self.state = state
        self._on_change = on_change

    def can(self, new: BotState) -> bool:
        return new in ALLOWED[self.state]

    def transition(self, new: BotState, reason: str = "") -> None:
        if new is self.state:
            return
        if not self.can(new):
            raise IllegalTransition(f"{self.state.value} -> {new.value} ({reason})")
        old, self.state = self.state, new
        if self._on_change:
            self._on_change(old, new, reason)
