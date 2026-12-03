"""The broker-agnostic adapter interface.

The live bot only ever talks to a ``BrokerAdapter``. The paper broker, OANDA,
IB Gateway and Rithmic adapters all implement the same methods, so a
strategy that runs on paper runs unchanged on a real account. Nothing in the
bot imports a broker library; adapters import theirs lazily.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from quant_lab.core.live.types import AccountSnapshot, BracketRequest, BrokerPosition, Fill


class BrokerError(RuntimeError):
    """A broker rejected or failed a request."""


class BrokerConnectionError(BrokerError):
    """The broker could not be reached, or answered with a server error
    (connection reset, TLS handshake timeout, DNS failure, HTTP 5xx/429).
    Transient: the request is worth trying again later, and the bot keeps
    running. Raised only after the adapter's own retries ran out.

    ``sent`` is False when the failure happened before the request left
    (e.g. the TLS handshake), so the broker cannot have acted on it."""

    def __init__(self, message: str, sent: bool = True) -> None:
        super().__init__(message)
        self.sent = sent


class BrokerAuthError(BrokerError):
    """The broker refused our credentials (HTTP 401/403). Never retried and
    never swallowed: the bot stops loudly, because waiting will not fix it."""


class BrokerAdapter(ABC):
    name: str = "broker"

    def connect(self) -> None:
        """Open sessions / sockets. Default: nothing to do."""

    def disconnect(self) -> None:
        """Close sessions / sockets. Default: nothing to do."""

    @abstractmethod
    def account(self) -> AccountSnapshot: ...

    @abstractmethod
    def positions(self) -> List[BrokerPosition]: ...

    @abstractmethod
    def working_brackets(self) -> List[str]:
        """Client ids of brackets that still have resting orders."""

    @abstractmethod
    def place_bracket(self, req: BracketRequest) -> None:
        """Send entry + per-leg OCA stop/target. Must be idempotent on
        ``req.client_id``: re-sending an id the broker already has is a no-op,
        which is what makes a crash between "send" and "record" safe."""

    @abstractmethod
    def modify_stop(self, client_id: str, new_stop: float) -> None:
        """Move the stop of every open leg of a bracket."""

    @abstractmethod
    def cancel_bracket(self, client_id: str) -> None:
        """Cancel the entry (if unfilled) and all resting exit orders."""

    @abstractmethod
    def close_bracket(self, client_id: str) -> None:
        """Market-close whatever the bracket still holds and cancel its exits."""

    @abstractmethod
    def poll_fills(self) -> List[Fill]:
        """Executions since the previous call, oldest first."""
