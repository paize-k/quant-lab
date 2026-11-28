"""Futures live execution (Milestone 4).

``build_futures_bot`` wires a strategy to a broker with the backtest's exact
rules. Adapters: the shared ``PaperBroker`` (default), ``IBGatewayAdapter``
(optional ``ib_async``) and a ``RithmicAdapter`` placeholder. State goes to
``futures_state.db``.
"""

from quant_lab.futures.execution.bot import DEFAULT_DB, build_futures_bot, futures_model, live_contract_month

__all__ = ["DEFAULT_DB", "build_futures_bot", "futures_model", "live_contract_month"]
