"""Build a live forex bot with exactly the backtest's rules.

Same ``ForexExecutionModel`` as ``forex.engine.run_backtest`` (bid/ask fills,
commission, risk sizing with the margin cap, rollover and news blocks), the
same breakers from ``ForexRiskLimits`` (trading day = New York day), plus
the cross-pair currency-exposure cap. State goes to ``forex_state.db``.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Mapping, Optional, Sequence, Tuple, Union

from quant_lab.core.engine import ScaleOutRule
from quant_lab.core.live import BotConfig, BreakerConfig, LiveBot, PaperBroker, StateStore
from quant_lab.core.live.alerts import Reporter, WebhookAlerter
from quant_lab.core.live.broker import BrokerAdapter
from quant_lab.core.strategy import BaseStrategy
from quant_lab.forex.config.pairs import ForexPairSpec
from quant_lab.forex.config.risk import ForexRiskLimits
from quant_lab.forex.engine import ForexExecutionModel, NewsWindow
from quant_lab.forex.execution.exposure import CurrencyExposureGuard

DEFAULT_DB = "forex_state.db"


def forex_model(pair: ForexPairSpec, limits: ForexRiskLimits, rates: Optional[Mapping[str, float]] = None,
                news_windows: Sequence[NewsWindow] = (), slippage_pips: float = 0.0) -> ForexExecutionModel:
    return ForexExecutionModel(pair, account_currency=pair.account_currency, rates=rates,
                               slippage_pips=slippage_pips,
                               block_rollover_entries=limits.block_rollover_entries,
                               news_windows=news_windows)


def build_forex_bot(
    strategy: BaseStrategy,
    pair: ForexPairSpec,
    broker: Optional[BrokerAdapter] = None,
    db_path: Union[str, Path, StateStore] = DEFAULT_DB,
    limits: Optional[ForexRiskLimits] = None,
    rates: Optional[Mapping[str, float]] = None,
    news_windows: Sequence[NewsWindow] = (),
    initial_balance: float = 100_000.0,
    scale_out: bool = False,
    webhook_url: Optional[str] = None,
    notifier=None,
    bot_name: Optional[str] = None,
    max_bar_age: Optional[timedelta] = None,
    log_bars: bool = False,
    source: Optional[str] = None,
) -> Tuple[LiveBot, BrokerAdapter]:
    """Returns ``(bot, broker)``. Pass one ``StateStore`` as ``db_path`` to
    several bots so the exposure cap sees all pairs."""
    limits = limits or ForexRiskLimits()
    model = forex_model(pair, limits, rates, news_windows)
    broker = broker or PaperBroker(model, initial_balance, currency=pair.account_currency)
    name = bot_name or pair.symbol
    store = db_path.for_bot(name) if isinstance(db_path, StateStore) else StateStore(db_path, name, source)
    if source:
        store.source = source
    cfg = BotConfig(
        name=name, symbol=pair.symbol, risk_per_trade=limits.risk_per_trade,
        scale_out=ScaleOutRule(1.5, 0.5, 0.0) if scale_out else None,
        breakers=BreakerConfig(limits.max_daily_loss, limits.max_consecutive_losses,
                               limits.stale_feed_seconds, day_tz="America/New_York"),
        max_bar_age=max_bar_age, log_bars=log_bars,
    )
    reporter = Reporter(name, store, alerter=WebhookAlerter(webhook_url), notifier=notifier)
    bot = LiveBot(cfg, strategy, broker, model, store, reporter=reporter,
                  guard=CurrencyExposureGuard(store, limits))
    return bot, broker
