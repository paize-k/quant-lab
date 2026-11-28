"""Forex live execution (Milestone 4).

Planned: a ``ForexBrokerAdapter`` interface with a paper adapter and an
OANDA v20 adapter (REST + pricing stream) first, IBKR FX optional; server-side
SL/TP on every fill, ATR trailing-stop updates, currency-exposure caps across
pairs, and the ``forex_state.db`` SQLite state machine.
"""
