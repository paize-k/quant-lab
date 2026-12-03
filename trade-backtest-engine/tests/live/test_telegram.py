import io
import threading
import time

import pytest

import run_forex_bot
from quant_lab.core import Signal, SignalAction
from quant_lab.core.live import BotConfig, LiveBot, PaperBroker, ReplayFeed, Reporter, StateStore
from quant_lab.core.live.telegram import TelegramNotifier, find_chat_ids
from tests.live.helpers import Model, Script, bars

TOKEN = "123456:SECRET-token-value"


class FakeTelegram:
    """Records sendMessage calls; replies with a scripted list of (status, json)."""

    def __init__(self, replies=None, raise_with=None):
        self.calls, self.replies, self.raise_with = [], list(replies or []), raise_with

    def __call__(self, url, body):
        import json
        self.calls.append((url, json.loads(body)))
        if self.raise_with:
            raise self.raise_with
        return self.replies.pop(0) if self.replies else (200, {"ok": True})

    @property
    def texts(self):
        return [b["text"] for _, b in self.calls]


def notifier(post, **kw):
    kw.setdefault("threaded", False)
    kw.setdefault("sleep", lambda s: None)
    kw.setdefault("err", io.StringIO())
    return TelegramNotifier(TOKEN, "42", post=post, **kw)


# ------------------------------------------------------------ messages
def test_new_trade_message_has_what_a_copy_trader_needs():
    tg = FakeTelegram()
    n = notifier(tg, label="donchian H4", copy_balance=10_000)
    n.notify("EUR_USD", "bracket_sent", "info", {
        "symbol": "EUR_USD", "side": 1, "qty": 250_000, "order_type": "market", "entry": 1.08500,
        "stop": 1.08300, "legs": [[250_000, 1.08900]], "risk_money": 500.0, "balance": 100_000.0,
        "risk_pct": 0.5, "pip_size": 0.0001, "tag": "donchian_long"})
    (url, body), = tg.calls
    assert url.endswith("/sendMessage") and body["chat_id"] == "42"
    text = body["text"]
    for part in ("[donchian H4]", "NEW TRADE: BUY EUR_USD", "about 1.085", "Stop: 1.083 (20.0 pips)",
                 "Target: 1.089 (2.0R)", "Size: 250,000 units (2.50 lots)", "Risk: 0.50% of balance",
                 "Your size at 10,000: 25,000 units (0.25 lots)", "Reason: donchian_long"):
        assert part in text, (part, text)


def test_trade_without_target_and_close_in_r():
    tg = FakeTelegram()
    n = notifier(tg)
    n.notify("USD_JPY", "bracket_sent", "info", {"side": -1, "qty": 1000, "entry": 150.0, "stop": 151.0,
                                                  "legs": [[1000, None]], "pip_size": 0.01})
    n.notify("USD_JPY", "trade_closed", "info", {"side": -1, "entry_price": 150.0, "exit_price": 148.0,
                                                  "net_pnl": 1000.0, "risk_money": 500.0, "reason": "stop"})
    assert "SELL USD_JPY" in tg.texts[0] and "(100.0 pips)" in tg.texts[0] and "Target: none" in tg.texts[0]
    assert "CLOSED: SELL USD_JPY" in tg.texts[1] and "P&L: +1,000.00 (+2.00R)" in tg.texts[1]


def test_quiet_events_send_nothing_and_stop_moves_are_deduplicated():
    tg = FakeTelegram()
    n = notifier(tg)
    for ev in ("bar", "transition", "reconciled", "listening", "run_config"):
        n.notify("EUR_USD", ev, "info", {})
    n.notify("EUR_USD", "stop_modified", "info", {"stop": 1.08})
    n.notify("EUR_USD", "stop_modified", "info", {"stop": 1.08})     # same stop again: skip
    n.notify("EUR_USD", "stop_modified", "info", {"stop": 1.081})
    assert tg.texts == ["MOVE STOP EUR_USD: new stop 1.08", "MOVE STOP EUR_USD: new stop 1.081"]


def test_blocked_signals_only_when_asked():
    tg = FakeTelegram()
    notifier(tg).notify("EUR_USD", "macro_block", "info", {"side": "long", "filter": "carry", "reason": "x"})
    assert tg.calls == []
    notifier(tg, send_blocked=True).notify(
        "EUR_USD", "macro_block", "info", {"side": "long", "filter": "carry", "reason": "negative carry"})
    assert tg.texts == ["BLOCKED BUY EUR_USD: carry filter: negative carry (no trade taken)"]


def test_network_down_is_sent_once_and_back_once():
    tg = FakeTelegram()
    n = notifier(tg)
    for _ in range(3):
        n.notify("EUR_USD", "network_error", "warning", {"error": "reset"})
    n.notify("EUR_USD", "network_ok", "info", {})
    n.notify("EUR_USD", "network_ok", "info", {})
    assert [t.split(" ")[0:2] for t in tg.texts] == [["NETWORK", "DOWN"], ["NETWORK", "BACK"]]


# ------------------------------------------------------------ safety
def test_failures_never_raise_and_never_print_the_token():
    err = io.StringIO()
    tg = FakeTelegram(raise_with=OSError(f"cannot reach https://api.telegram.org/bot{TOKEN}/sendMessage"))
    n = notifier(tg, err=err, attempts=3)
    n.notify("EUR_USD", "halted", "critical", {"reason": "test"})
    assert len(tg.calls) == 3 and n.failed == 1 and n.sent == 0
    assert TOKEN not in err.getvalue() and "***" in err.getvalue()


def test_bad_token_is_not_retried_and_429_waits_as_told():
    slept = []
    tg = FakeTelegram([(401, {"ok": False, "description": "Unauthorized"})])
    n = notifier(tg, sleep=slept.append)
    n.send("x")
    assert len(tg.calls) == 1 and n.failed == 1
    tg = FakeTelegram([(429, {"ok": False, "parameters": {"retry_after": 7}}), (200, {"ok": True})])
    n = notifier(tg, sleep=slept.append)
    n.send("x")
    assert n.sent == 1 and 7.0 in slept


def test_threaded_send_does_not_block_the_caller_and_drops_when_full():
    gate = threading.Event()

    def slow_post(url, body):
        gate.wait(5)
        return 200, {"ok": True}

    n = TelegramNotifier(TOKEN, "42", post=slow_post, max_queue=2, min_interval=0, err=io.StringIO())
    t0 = time.monotonic()
    for i in range(10):
        n.notify("EUR_USD", "halted", "critical", {"reason": str(i)})
    assert time.monotonic() - t0 < 0.5             # Telegram hanging never holds the bot up
    assert n.dropped >= 7
    gate.set()
    n.close(timeout=5)
    assert n.sent == 10 - n.dropped


def test_reporter_survives_a_broken_notifier():
    class Boom:
        def notify(self, *a):
            raise RuntimeError("boom")
    store = StateStore(":memory:", "X")
    Reporter("X", store, notifier=Boom())("trade_closed", net_pnl=1.0)
    assert store.events("trade_closed")


def test_from_env():
    assert TelegramNotifier.from_env({}) is None
    assert TelegramNotifier.from_env({"TELEGRAM_BOT_TOKEN": TOKEN}) is None
    n = TelegramNotifier.from_env({"TELEGRAM_BOT_TOKEN": TOKEN, "TELEGRAM_CHAT_ID": " 42 ",
                                   "TELEGRAM_BLOCKED": "1", "TELEGRAM_COPY_BALANCE": "10,000"},
                                  threaded=False)
    assert n.chat_id == "42" and n.send_blocked and n.copy_balance == 10_000


def test_find_chat_ids():
    def post(url, body):
        return 200, {"ok": True, "result": [{"message": {"chat": {"id": 42, "first_name": "Praise"}}},
                                            {"message": {"chat": {"id": 42, "first_name": "Praise"}}}]}
    assert find_chat_ids(TOKEN, post) == ([("42", "Praise")], None)
    chats, err = find_chat_ids(TOKEN, lambda u, b: (401, {"ok": False, "description": "Unauthorized"}))
    assert chats == [] and "check TELEGRAM_BOT_TOKEN" in err and TOKEN not in err


# ------------------------------------------------------------ end to end
def test_live_bot_sends_new_trade_fill_and_close():
    tg = FakeTelegram()
    n = notifier(tg)
    store = StateStore(":memory:", "X")
    broker = PaperBroker(Model(), 100_000)
    plan = {0: Signal(SignalAction.ENTER_LONG, stop_loss=98.0, take_profit=104.0, tag="test")}
    bot = LiveBot(BotConfig("X", "X", risk_per_trade=0.005), Script(plan=plan), broker, Model(), store,
                  reporter=Reporter("X", store, notifier=n))
    data = bars([(100, 100.5, 99.5, 100), (100, 101, 99.8, 101), (101, 105, 100.5, 104.5), (104, 104, 103, 103)])
    bot.run(ReplayFeed(data, hooks=[broker.on_bar]))
    texts = tg.texts
    assert texts[0].startswith("NEW TRADE: BUY X") and "Risk: 0.50% of balance (500.00 of 100,000.00)" in texts[0]
    assert texts[1].startswith("FILLED BUY X at 100")
    assert texts[2].startswith("CLOSED: BUY X") and "(+2.00R)" in texts[2]


def test_runner_test_command(monkeypatch, capsys):
    monkeypatch.setattr(run_forex_bot, "load_env", lambda: None)
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    assert run_forex_bot.main(["--telegram-test"]) == 2
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    tg = FakeTelegram()
    monkeypatch.setattr(TelegramNotifier, "_http_post", lambda self, u, b: tg(u, b))
    assert run_forex_bot.main(["--telegram-test"]) == 0
    assert tg.texts == ["Quant Lab test: Telegram alerts are working."]
    assert TOKEN not in capsys.readouterr().out


def test_runner_sends_start_trades_and_stop(tmp_path, monkeypatch):
    monkeypatch.setattr(run_forex_bot, "load_env", lambda: None)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", TOKEN)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    tg = FakeTelegram()
    monkeypatch.setattr(TelegramNotifier, "_http_post", lambda self, u, b: tg(u, b))
    orig = TelegramNotifier.__init__

    def fast(self, *a, **kw):
        kw["min_interval"] = 0
        orig(self, *a, **kw)
    monkeypatch.setattr(TelegramNotifier, "__init__", fast)
    rc = run_forex_bot.main(["--strategy", "breakout", "--pairs", "EUR_USD", "--days", "30",
                             "--db", str(tmp_path / "d.db")])
    assert rc == 0
    texts = tg.texts
    assert texts[0].startswith("Bot started: breakout M15 on EUR_USD")
    assert texts[-1].startswith("Bot stopped")
    trades = StateStore(tmp_path / "d.db", "EUR_USD").trades()
    assert sum(t.startswith("[breakout M15] NEW TRADE") for t in texts) >= len(trades) > 0
    assert sum(t.startswith("[breakout M15] CLOSED") for t in texts) == len(trades)
