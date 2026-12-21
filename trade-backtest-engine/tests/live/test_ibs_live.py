"""The IBS paper bot keeps the daily history the runner seeds, through the
live bot's start-up (which calls strategy.reset())."""

from dataclasses import replace
from datetime import date, timedelta

from quant_lab.core.live import ReplayFeed
from quant_lab.forex.config import get_pair
from quant_lab.forex.execution import build_forex_bot
from quant_lab.forex.strategies.ibs import IBSMeanReversion
from tests.forex.test_ibs import falling, session

import run_forex_bot


def test_seeded_history_survives_bot_start_and_the_bot_buys():
    strat = IBSMeanReversion(**run_forex_bot.IBS_FROZEN)
    strat.seed_daily([(date(2023, 1, 2) + timedelta(days=k), 101.0, 99.0, 100.0) for k in range(300)])
    bot, broker = build_forex_bot(strat, get_pair("SPX500_USD"), db_path=":memory:")
    bot.start()
    assert len(strat.closes) == 300 and strat.ma_value(date(2024, 1, 8)) is not None
    bars = session(date(2024, 1, 8), falling()) + session(date(2024, 1, 9), [100.0] * 30 + [101.0] * 48)
    bars = [replace(b, symbol="SPX500_USD") for b in bars]   # the paper broker matches by symbol
    bot.run(ReplayFeed(bars, hooks=[broker.on_bar]))
    assert len(bot.store.trades()) == 1
