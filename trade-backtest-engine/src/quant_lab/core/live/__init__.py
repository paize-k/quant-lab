"""Shared, broker-agnostic live trading machinery (Milestone 4).

Generic pieces only: the adapter interface, the paper broker, the SQLite
state store, the position state machine, circuit breakers, JSON logging and
webhook alerts, and the bot loop. Futures- and forex-specific adapters and
risk rules live in ``quant_lab.futures.execution`` and
``quant_lab.forex.execution``.
"""

from quant_lab.core.live.alerts import JsonFormatter, Reporter, WebhookAlerter, json_logger
from quant_lab.core.live.bot import BotConfig, LiveBot, run_together
from quant_lab.core.live.breakers import BreakerConfig, CircuitBreakers
from quant_lab.core.live.broker import (
    BrokerAdapter, BrokerAuthError, BrokerConnectionError, BrokerError,
)
from quant_lab.core.live.feed import DataFeed, HookedFeed, ReplayFeed
from quant_lab.core.live.paper import PaperBroker
from quant_lab.core.live.state_machine import BotState, IllegalTransition, StateMachine
from quant_lab.core.live.store import StateStore
from quant_lab.core.live.types import (
    AccountSnapshot, BracketRequest, BrokerPosition, Fill, FillKind, Leg, WorkingBracket,
)

__all__ = [
    "AccountSnapshot", "BotConfig", "BotState", "BracketRequest", "BreakerConfig", "BrokerAdapter",
    "BrokerAuthError", "BrokerConnectionError", "BrokerError", "BrokerPosition", "CircuitBreakers", "DataFeed", "Fill", "FillKind",
    "HookedFeed", "IllegalTransition", "JsonFormatter", "Leg", "LiveBot", "PaperBroker", "ReplayFeed", "Reporter",
    "StateMachine", "StateStore", "WebhookAlerter", "WorkingBracket", "json_logger", "run_together",
]
