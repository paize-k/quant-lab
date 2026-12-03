"""Build a live futures bot with exactly the backtest's rules.

``build_futures_bot`` wires a strategy to any ``BrokerAdapter`` using the
same ``FuturesExecutionModel`` as ``futures.engine.run_backtest``: tick
slippage, per-side fees, margin-capped sizing, RTH session and auto-flatten
10 minutes before the close, the 1.5R scale-out with breakeven + 1 tick, and
the -2% / 4-loss / 2s-stale-feed circuit breakers from ``FuturesRiskLimits``.
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Optional, Tuple, Union

from quant_lab.core.engine import ScaleOutRule
from quant_lab.core.live import BotConfig, BreakerConfig, LiveBot, PaperBroker, StateStore
from quant_lab.core.live.alerts import Reporter, WebhookAlerter
from quant_lab.core.live.broker import BrokerAdapter
from quant_lab.core.strategy import BaseStrategy
from quant_lab.futures.config.contracts import FuturesContractSpec
from quant_lab.futures.config.risk import FuturesRiskLimits
from quant_lab.futures.config.sessions import CHICAGO, FuturesSessions, get_sessions
from quant_lab.futures.data.rollover import roll_date
from quant_lab.futures.engine import FuturesExecutionModel

DEFAULT_DB = "futures_state.db"


def futures_model(spec: FuturesContractSpec, limits: FuturesRiskLimits, use_sessions: bool = True,
                  rth_only: bool = True) -> FuturesExecutionModel:
    """The same execution model ``run_backtest`` builds."""
    sessions = get_sessions(spec.sessions_key) if use_sessions else None
    if sessions is not None:
        sessions = FuturesSessions(sessions.globex, sessions.rth, limits.flatten_minutes_before_close)
    return FuturesExecutionModel(spec, sessions=sessions, rth_only=rth_only,
                                 auto_flatten=limits.auto_flatten_before_close and use_sessions,
                                 intraday=use_sessions and limits.auto_flatten_before_close,
                                 max_contracts=limits.max_contracts_per_symbol)


def build_futures_bot(
    strategy: BaseStrategy,
    spec: FuturesContractSpec,
    broker: Optional[BrokerAdapter] = None,
    db_path: Union[str, Path] = DEFAULT_DB,
    limits: Optional[FuturesRiskLimits] = None,
    initial_balance: float = 100_000.0,
    use_sessions: bool = True,
    rth_only: bool = True,
    scale_out: bool = True,
    webhook_url: Optional[str] = None,
    notifier=None,
    bot_name: Optional[str] = None,
    max_bar_age: Optional[timedelta] = None,
    log_bars: bool = False,
    source: Optional[str] = None,
) -> Tuple[LiveBot, BrokerAdapter]:
    """Returns ``(bot, broker)``. With ``broker=None`` you get a
    ``PaperBroker`` (feed its ``on_bar`` with each bar, see ``ReplayFeed``)."""
    limits = limits or FuturesRiskLimits()
    model = futures_model(spec, limits, use_sessions, rth_only)
    broker = broker or PaperBroker(model, initial_balance)
    name = bot_name or spec.symbol
    store = StateStore(db_path, name, source)
    cfg = BotConfig(
        name=name, symbol=spec.symbol, risk_per_trade=limits.risk_per_trade,
        scale_out=ScaleOutRule(limits.scale_out_r, limits.scale_out_fraction,
                               limits.breakeven_offset_ticks * spec.tick_size) if scale_out else None,
        breakers=BreakerConfig(limits.max_daily_loss, limits.max_consecutive_losses,
                               limits.stale_feed_seconds, day_tz=CHICAGO),
        max_bar_age=max_bar_age, log_bars=log_bars,
    )
    reporter = Reporter(name, store, alerter=WebhookAlerter(webhook_url), notifier=notifier)
    return LiveBot(cfg, strategy, broker, model, store, reporter=reporter), broker


def live_contract_month(spec: FuturesContractSpec, today: date) -> str:
    """``YYYYMM`` of the contract to trade today: the front month, or the
    next one once today is on/after the front month's roll date."""
    year, month = spec.front_month(today)
    if today >= roll_date(spec, year, month):
        year, month = spec.front_month(date(year + (month == 12), month % 12 + 1, 1))
    return f"{year}{month:02d}"
