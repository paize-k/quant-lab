from datetime import timedelta

import pytest

from quant_lab.core import Signal, SignalAction
from quant_lab.core.engine import BacktestConfig, Backtester, ScaleOutRule
from quant_lab.core.live import (
    BotConfig, BotState, BracketRequest, BreakerConfig, DataFeed, FillKind, Leg, LiveBot, PaperBroker,
    ReplayFeed, StateStore,
)
from quant_lab.core.types import OrderType
from tests.live.conftest import T0
from tests.live.helpers import Model, Script, bars, flat


def make_bot(plan, broker=None, store=None, **cfg):
    broker = broker or PaperBroker(Model(), 100_000)
    store = store or StateStore(":memory:", "X")
    bot = LiveBot(BotConfig("X", "X", **cfg), Script(plan=plan), broker, Model(), store)
    return bot, broker, store


# ------------------------------------------------------------ paper broker
def test_paper_stop_beats_target_on_same_bar_and_oca_cancels_sibling():
    b = PaperBroker(Model(), 10_000)
    b.place_bracket(BracketRequest("c", "X", 1, OrderType.MARKET, 99.0, [Leg(10, 101.0)]))
    b.place_bracket(BracketRequest("c", "X", 1, OrderType.MARKET, 99.0, [Leg(10, 101.0)]))  # idempotent
    b.on_bar(bars([(100, 100.5, 99.5, 100)])[0])                # entry at the open
    b.on_bar(bars([(100, 102, 98, 100)], start=T0 + timedelta(minutes=15))[0])  # both touched
    kinds = [f.kind for f in b.poll_fills()]
    assert kinds == [FillKind.ENTRY, FillKind.STOP]              # pessimistic: stop first
    assert b.working_brackets() == [] and b.positions() == []
    assert b.balance == pytest.approx(10_000 - 10)


def test_paper_gap_through_stop_fills_at_open():
    b = PaperBroker(Model(), 10_000)
    b.place_bracket(BracketRequest("c", "X", 1, OrderType.MARKET, 99.0, [Leg(10, None)]))
    bs = bars([(100, 100.5, 99.5, 100), (97, 97.5, 96, 97)])
    for x in bs:
        b.on_bar(x)
    stop = b.poll_fills()[-1]
    assert stop.kind is FillKind.STOP and stop.price == 97     # worse than the 99 stop


def test_paper_state_survives_restart(tmp_path):
    p = tmp_path / "paper.json"
    b = PaperBroker(Model(), 10_000, state_path=p)
    b.place_bracket(BracketRequest("c", "X", -1, OrderType.MARKET, 101.0, [Leg(5, 98.0)]))
    b.on_bar(flat(1)[0])
    again = PaperBroker(Model(), 0, state_path=p)
    assert again.working_brackets() == ["c"] and again.positions()[0].qty == -5
    assert [f.kind for f in again.poll_fills()] == [FillKind.ENTRY]


# --------------------------------------------------------------------- bot
def run_both(strategy_plan, ohlc, scale=None):
    data = bars(ohlc)
    bt = Backtester(Script(plan=strategy_plan), Model(), BacktestConfig(100_000, scale_out=scale)).run(data)
    bot, broker, store = make_bot(strategy_plan, scale_out=scale)
    bot.run(ReplayFeed(data, hooks=[broker.on_bar]))
    return bt, store.trades(), bot


def test_live_matches_backtest_entry_exit_and_pnl():
    plan = {0: Signal(SignalAction.ENTER_LONG, stop_loss=98.0, take_profit=104.0),
            5: Signal(SignalAction.ENTER_SHORT, stop_loss=106.0, take_profit=100.0)}
    ohlc = [(100, 100.5, 99.5, 100), (100, 101, 99.8, 101), (101, 103, 100.5, 102.5),
            (102.5, 104.5, 102, 104), (104, 104.5, 103, 103.5), (103.5, 104, 103, 103.8),
            (103.8, 104, 102, 102.2), (102.2, 102.5, 99.5, 100.0), (100, 100.2, 99.8, 100)]
    bt, live, bot = run_both(plan, ohlc)
    assert [(t.exit_reason, t.entry_price, t.exit_price) for t in bt.trades] == \
           [(t["exit_reason"], t["entry_price"], t["exit_price"]) for t in live]
    assert sum(t.net_pnl for t in bt.trades) == pytest.approx(sum(t["net_pnl"] for t in live))
    assert bot.fsm.state is BotState.STOPPED


def test_scale_out_leg_fills_then_stop_moves_to_breakeven():
    plan = {0: Signal(SignalAction.ENTER_LONG, stop_loss=98.0, take_profit=106.0)}
    ohlc = [(100, 100.5, 99.5, 100), (100, 100.5, 99.8, 100.2), (100.2, 103.2, 100.1, 103),  # 1.5R = 103
            (103, 103.2, 102, 102.5), (102.5, 102.6, 99.0, 99.5), (99.5, 99.6, 99.4, 99.5)]
    bt, live, bot = run_both(plan, ohlc, ScaleOutRule(1.5, 0.5, 0.25))
    fills = bot.store.fills(live[0]["client_id"])
    assert [f["kind"] for f in fills] == ["entry", "target", "stop"]
    assert fills[2]["price"] == pytest.approx(100.25)            # breakeven + offset
    assert live[0]["net_pnl"] == pytest.approx(bt.trades[0].net_pnl)
    assert bot.store.events("stop_to_breakeven")


def test_unfilled_stop_entry_expires_after_one_bar():
    plan = {0: Signal(SignalAction.ENTER_LONG, order_type=OrderType.STOP, entry_price=105.0, stop_loss=98.0)}
    bot, broker, store = make_bot(plan)
    bot.run(ReplayFeed(flat(4), hooks=[broker.on_bar]))
    assert store.trades() == [] and store.events("entry_expired")
    assert broker.working_brackets() == []


def test_restart_mid_trade_resumes_and_matches_uninterrupted_run(tmp_path):
    plan = {0: Signal(SignalAction.ENTER_LONG, stop_loss=98.0, take_profit=103.0)}
    ohlc = [(100, 100.5, 99.5, 100)] * 3 + [(100, 101, 99.9, 100.8), (100.8, 103.5, 100.5, 103)] + \
           [(103, 103.2, 102.8, 103)] * 2
    data = bars(ohlc)
    ref_bot, ref_broker, ref_store = make_bot(plan)
    ref_bot.run(ReplayFeed(data, hooks=[ref_broker.on_bar]))

    db, pj = tmp_path / "s.db", tmp_path / "paper.json"
    broker = PaperBroker(Model(), 100_000, state_path=pj)
    bot, _, _ = make_bot(plan, broker=broker, store=StateStore(db, "X"))
    bot.start()
    for x in data[:3]:                       # crash while in position: no stop() call
        broker.on_bar(x)
        bot.step(x)
    assert bot.fsm.state is BotState.IN_POSITION

    broker2 = PaperBroker(Model(), 0, state_path=pj)        # "server" still has the position
    store2 = StateStore(db, "X")
    bot2 = LiveBot(BotConfig("X", "X"), Script(plan={}), broker2, Model(), store2)
    assert bot2.bars_seen == 3                                 # restored from SQLite
    bot2.run(ReplayFeed(data[3:], hooks=[broker2.on_bar]))
    assert store2.events("crash_recovery")
    assert [e["data"]["state"] for e in store2.events("reconciled")][-1] == "in_position"
    got = [(t["exit_reason"], t["exit_price"], t["net_pnl"]) for t in store2.trades()]
    assert got == [(t["exit_reason"], t["exit_price"], t["net_pnl"]) for t in ref_store.trades()]


def test_reconcile_halts_on_position_the_database_does_not_know():
    broker = PaperBroker(Model(), 100_000)
    broker.place_bracket(BracketRequest("manual", "X", 1, OrderType.MARKET, 90.0, [Leg(3, None)]))
    broker.on_bar(flat(1)[0])
    bot, _, store = make_bot({}, broker=broker)
    bot.start()
    assert bot.fsm.state is BotState.HALTED
    assert "position mismatch" in store.events("halted")[-1]["data"]["reason"]


def test_reconcile_drops_bracket_recorded_but_never_sent():
    from quant_lab.core.live.types import WorkingBracket
    store = StateStore(":memory:", "X")
    store.add_bracket(WorkingBracket("X-lost", "X", 1, 98.0, [Leg(1, None)]), "market", None, 2.0)
    store.set(fsm_state="entry_pending")                     # crashed between write and send
    bot, _, _ = make_bot({}, store=store)
    bot.start()
    assert bot.fsm.state is BotState.FLAT and store.bracket("X-lost")["status"] == "cancelled"


class StaleFeed(DataFeed):
    """Bars arrive, but the heartbeat says the feed went quiet 5s ago."""

    def __init__(self, data):
        self.data, self.i = data, 0

    def now(self):
        return self.data[min(self.i, len(self.data) - 1)].ts

    @property
    def last_update(self):
        return self.now() - timedelta(seconds=5)

    def next_bar(self):
        if self.i >= len(self.data):
            return None
        self.i += 1
        return self.data[self.i - 1]

    @property
    def finished(self):
        return self.i >= len(self.data)


def test_stale_feed_blocks_entries():
    plan = {0: Signal(SignalAction.ENTER_LONG, stop_loss=98.0)}
    bot, broker, store = make_bot(plan)
    bot.run(StaleFeed(flat(3)))
    assert store.events("feed_stale")
    assert [e["data"]["reason"] for e in store.events("entry_blocked")] == ["stale_feed"]


def test_loss_streak_breaker_blocks_next_entry():
    lose = lambda i: {i: Signal(SignalAction.ENTER_LONG, stop_loss=99.0)}
    plan = {**lose(0), **lose(3), **lose(6)}
    ohlc = [(100, 100.2, 99.8, 100)] + [(100, 100.2, 98.5, 99.0)] + [(100, 100.2, 99.8, 100)] * 2 \
        + [(100, 100.2, 98.5, 99.0)] + [(100, 100.2, 99.8, 100)] * 2 + [(100, 100.2, 99.8, 100)] * 2
    data = bars(ohlc)
    bot, broker, store = make_bot(plan, breakers=BreakerConfig(max_consecutive_losses=2))
    bot.run(ReplayFeed(data, hooks=[broker.on_bar]))
    assert len(store.trades()) == 2
    assert store.events("breaker_trip")[0]["data"]["reason"] == "loss_streak"
    assert store.events("entry_blocked")[0]["data"]["reason"] == "loss_streak"


def test_kill_switch_flattens_and_halts():
    plan = {0: Signal(SignalAction.ENTER_LONG, stop_loss=98.0)}
    bot, broker, store = make_bot(plan)
    data = flat(4)
    bot.start()
    for x in data[:2]:
        broker.on_bar(x)
        bot.step(x)
    bot.kill_switch("test")
    broker.on_bar(data[2])
    assert bot.fsm.state is BotState.HALTED and broker.positions() == []
    assert [f.kind for f in broker.poll_fills()] == [FillKind.CLOSE]


def test_bot_sends_no_orders_on_bars_older_than_max_bar_age():
    from datetime import timedelta as td
    plan = {0: Signal(SignalAction.ENTER_LONG, stop_loss=98.0), 1: Signal(SignalAction.ENTER_LONG, stop_loss=98.0)}
    bot, broker, store = make_bot(plan, max_bar_age=td(minutes=30))
    data = flat(3)
    bot.start()
    bot.step(data[0], now=data[0].ts + td(days=300))       # a January bar seen in December
    assert broker.working_brackets() == [] and store.events("stale_bar")
    bot.step(data[1], now=data[1].ts + td(minutes=1))       # a fresh bar trades normally
    assert len(broker.working_brackets()) == 1
