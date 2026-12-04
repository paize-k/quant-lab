"""Several bots on one broker account (the ORB bot's NAS100 + SPX500, the
Donchian bot's 7 pairs). OANDA shows every bot every transaction on the
account; each bot must act only on its own orders.

Regression for 4 Dec 2026: the SPX500 bot applied NAS100's close fill, so it
recorded a duplicate fill (NAS100's P&L doubled to +158.67 instead of +79.33)
and switched *itself* to "flat" while its own short was still open, which is
why the dashboard said "Flat" next to "Open 1" and the 16:00 exit was missed.
"""



from quant_lab.core import Signal, SignalAction
from quant_lab.core.live import BotConfig, BotState, FillKind, LiveBot, PaperBroker, StateStore
from quant_lab.core.live.types import Fill
from tests.live.conftest import T0
from tests.live.helpers import Model, Script, flat


def share_fills(brokers):
    """Make every broker report every broker's fills, like one OANDA account."""
    polls = [b.poll_fills for b in brokers]
    inbox = {id(b): [] for b in brokers}

    def make(me):
        def poll():
            new = [f for p in polls for f in p()]
            for b in brokers:
                inbox[id(b)].extend(new)
            out, inbox[id(me)] = inbox[id(me)], []
            return out
        return poll
    for b in brokers:
        b.poll_fills = make(b)


def two_bots(plan_a, plan_b):
    store = StateStore(":memory:", "shared")
    bots = []
    for name, plan in (("A", plan_a), ("B", plan_b)):
        broker = PaperBroker(Model(), 100_000)
        bots.append(LiveBot(BotConfig(name, name), Script(plan=plan), broker, Model(), store.for_bot(name)))
    share_fills([b.broker for b in bots])
    return bots


def step_together(bots, n):
    series = {bot.cfg.symbol: flat(n, symbol=bot.cfg.symbol) for bot in bots}
    for i in range(n):
        for bot in bots:
            bar = series[bot.cfg.symbol][i]
            bot.broker.on_bar(bar)
            bot.step(bar)


def test_one_bots_close_does_not_flatten_or_double_count_another():
    long_ = Signal(SignalAction.ENTER_LONG, stop_loss=90.0)
    exit_ = Signal(SignalAction.EXIT)
    a, b = two_bots({1: long_, 4: exit_}, {1: long_})       # A exits, B keeps its trade
    for bot in (a, b):
        bot.start()
    step_together([a, b], 8)

    assert a.fsm.state is BotState.FLAT
    assert b.fsm.state is BotState.IN_POSITION              # was flipped to FLAT by A's close
    assert [x["bot"] for x in a.store.open_brackets(all_bots=True)] == ["B"]
    a_cid, b_cid = a.store.trades()[0]["client_id"], b.store.open_brackets()[0]["client_id"]
    assert [f["kind"] for f in a.store.fills(a_cid)] == ["entry", "close"]   # no copies
    assert [f["kind"] for f in b.store.fills(b_cid)] == ["entry"]
    trades = a.store.trades()
    assert len(trades) == 1 and trades[0]["bot"] == "A"
    assert b.store.trades() == []
    assert not [e for e in b.store.events("fill") if e["data"]["client_id"].startswith("A-")]


def test_same_broker_fill_twice_is_recorded_once():
    store = StateStore(":memory:", "X")
    bot = LiveBot(BotConfig("X", "X"), Script(plan={}), PaperBroker(Model(), 100_000), Model(), store)
    bot.start()
    from quant_lab.core.live import WorkingBracket, Leg
    store.add_bracket(WorkingBracket("X-1", "X", 1, 90.0, [Leg(10, None)]), "market", None, 100.0, None)
    f = Fill("X-1", None, FillKind.ENTRY, 1, 10, 100.0, T0, broker_id="7")
    bot._apply_fill(f)
    bot._apply_fill(f)
    assert len(store.fills("X-1")) == 1
