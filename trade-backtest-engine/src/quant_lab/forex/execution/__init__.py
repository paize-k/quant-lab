"""Forex live execution (Milestone 4).

``build_forex_bot`` wires a strategy to a broker with the backtest's exact
rules plus the currency-exposure cap. Adapters: the shared ``PaperBroker``
(default) and ``OandaAdapter`` (v20 REST, practice server by default), with
``OandaCandleFeed`` for live bid/ask candles. State goes to ``forex_state.db``.
"""

from quant_lab.forex.execution.bot import DEFAULT_DB, build_forex_bot, forex_model
from quant_lab.forex.execution.exposure import CurrencyExposureGuard, currency_exposure
from quant_lab.forex.execution.oanda import OandaAdapter, OandaCandleFeed, OandaClient

__all__ = ["DEFAULT_DB", "CurrencyExposureGuard", "OandaAdapter", "OandaCandleFeed", "OandaClient",
           "build_forex_bot", "currency_exposure", "forex_model"]
