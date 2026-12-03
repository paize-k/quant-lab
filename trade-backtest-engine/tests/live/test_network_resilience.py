"""Network drops must not kill a live bot (incident 3 Dec 2026: both OANDA
paper bots died on WinError 10054 / a TLS handshake timeout in the pricing
heartbeat). Transient errors are retried and logged; auth errors stay loud."""

import json
import urllib.error
from datetime import datetime, timezone

import pytest

from quant_lab.core.live import (
    BotConfig, BrokerAuthError, BrokerConnectionError, BrokerError, LiveBot, PaperBroker, ReplayFeed,
    StateStore, run_together,
)
from quant_lab.dashboard import launch
from quant_lab.forex.execution import oanda
from quant_lab.forex.execution.oanda import OandaCandleFeed, OandaClient
from tests.live.helpers import Model, Script, flat

RESET = BrokerConnectionError("network: [WinError 10054] connection forcibly closed", sent=False)
PRICE = {"prices": [{"tradeable": True, "bids": [{"price": "1.1"}], "asks": [{"price": "1.1002"}]}]}


class Scripted:
    """Transport that plays back a list of outcomes: (status, json) or an exception."""

    def __init__(self, *outcomes):
        self.outcomes, self.calls = list(outcomes), []

    def __call__(self, method, url, headers, body):
        self.calls.append(method)
        out = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(out, BaseException):
            raise out
        return out


def client(transport, **kw):
    waits, notes = [], []
    c = OandaClient("tok", "acc", transport=transport, sleep=waits.append, on_retry=notes.append, **kw)
    return c, waits, notes


# ------------------------------------------------------------ OANDA client
def test_get_retries_a_reset_with_backoff_then_succeeds():
    t = Scripted(RESET, RESET, (200, PRICE))
    c, waits, notes = client(t)
    assert c.request("GET", "/v3/accounts/{acct}/pricing") == PRICE
    assert waits == [2.0, 4.0] and len(t.calls) == 3
    assert [n["attempt"] for n in notes] == [1, 2] and "10054" in notes[0]["error"]
    assert "tok" not in json.dumps(notes)                  # never log the token


def test_gives_up_after_retries_with_a_connection_error():
    t = Scripted(RESET)
    c, waits, _ = client(t, retries=3)
    with pytest.raises(BrokerConnectionError):
        c.request("GET", "/v3/accounts/{acct}/summary")
    assert len(t.calls) == 3 and waits == [2.0, 4.0]


@pytest.mark.parametrize("status", [401, 403])
def test_auth_errors_are_never_retried(status):
    t = Scripted((status, {"errorMessage": "Insufficient authorization"}), (200, PRICE))
    c, waits, _ = client(t)
    with pytest.raises(BrokerAuthError, match="OANDA_API_TOKEN"):
        c.request("GET", "/v3/accounts/{acct}/pricing")
    assert len(t.calls) == 1 and waits == []


def test_other_4xx_is_a_plain_broker_error_not_retried():
    t = Scripted((400, {"errorMessage": "bad units"}))
    c, _, _ = client(t)
    with pytest.raises(BrokerError) as e:
        c.request("POST", "/v3/accounts/{acct}/orders", body={"order": {}})
    assert not isinstance(e.value, (BrokerConnectionError, BrokerAuthError)) and len(t.calls) == 1


def test_server_errors_retry_reads_but_never_resend_an_order():
    t = Scripted((503, {"errorMessage": "busy"}), (200, PRICE))
    c, _, _ = client(t)
    assert c.request("GET", "/v3/accounts/{acct}/pricing") == PRICE
    t = Scripted((503, {"errorMessage": "busy"}), (201, {}))
    c, _, _ = client(t)
    with pytest.raises(BrokerConnectionError):            # OANDA may have filled it: don't send twice
        c.request("POST", "/v3/accounts/{acct}/orders", body={"order": {}})
    assert t.calls == ["POST"]


def test_order_is_resent_only_if_it_never_left():
    t = Scripted(RESET, (201, {"ok": 1}))                  # handshake failed: nothing reached OANDA
    c, _, _ = client(t)
    assert c.request("POST", "/v3/accounts/{acct}/orders", body={"order": {}}) == {"ok": 1}
    t = Scripted(BrokerConnectionError("read timed out", sent=True), (201, {}))
    c, _, _ = client(t)
    with pytest.raises(BrokerConnectionError):
        c.request("POST", "/v3/accounts/{acct}/orders", body={"order": {}})
    assert len(t.calls) == 1


@pytest.mark.parametrize("exc, sent", [
    (urllib.error.URLError(ConnectionResetError(10054, "forcibly closed")), False),  # the 20:04 crash
    (urllib.error.URLError(TimeoutError("_ssl.c:1064: The handshake operation timed out")), False),  # 20:06
    (TimeoutError("read timed out"), True),
    (ConnectionResetError(10054, "reset while reading"), True),
])
def test_real_transport_turns_network_failures_into_connection_errors(monkeypatch, exc, sent):
    def boom(req, timeout):
        raise exc
    monkeypatch.setattr(oanda.urllib.request, "urlopen", boom)
    send = oanda._urllib_transport(5)
    with pytest.raises(BrokerConnectionError) as e:
        send("GET", "https://api-fxpractice.oanda.com/v3/x", {}, None)
    assert e.value.sent is sent


# ----------------------------------------------------------------- feed
NOON = datetime(2026, 12, 3, 20, 4, tzinfo=timezone.utc)


def test_heartbeat_survives_a_network_drop():
    c, _, _ = client(Scripted(RESET))
    feed = OandaCandleFeed(c, "EUR_USD", clock=lambda: NOON)
    feed.last_bar_ts = NOON                                # no candle due: heartbeat only
    assert feed.next_bar() is None
    assert "10054" in feed.last_error


def test_heartbeat_does_not_hide_a_bad_token():
    c, _, _ = client(Scripted((401, {"errorMessage": "bad token"})))
    feed = OandaCandleFeed(c, "EUR_USD", clock=lambda: NOON)
    with pytest.raises(BrokerAuthError):
        feed.next_bar()


# ------------------------------------------------------------------ bot
class Counting(Script):
    def reset(self):
        super().reset()
        self.seen = []

    def on_bar(self, bar, state):
        self.seen.append(bar.ts)
        return super().on_bar(bar, state)


class Flaky(PaperBroker):
    """Paper broker whose ``account()`` call fails ``n`` times from the Nth use."""

    def __init__(self, fail_from, times):
        super().__init__(Model(), 100_000)
        self.uses, self.fail_from, self.times = 0, fail_from, times

    def account(self):
        self.uses += 1
        if self.uses >= self.fail_from and self.times > 0:
            self.times -= 1
            raise RESET
        return super().account()


def _bot(broker):
    strat = Counting(plan={})
    bot = LiveBot(BotConfig("X", "X"), strat, broker, Model(), StateStore(":memory:", "X"))
    return bot, strat


@pytest.mark.parametrize("loop", ["run", "together"])
def test_bot_keeps_running_and_retries_the_bar(loop):
    data = flat(6)
    broker = Flaky(fail_from=3, times=2)                   # bar 3 fails twice, then works
    bot, strat = _bot(broker)
    feed = ReplayFeed(data, hooks=[broker.on_bar])
    sleeps = []
    if loop == "run":
        bot.run(feed, sleep=sleeps.append)
    else:
        run_together([(bot, feed)], sleep=sleeps.append)
    assert strat.seen == [b.ts for b in data]              # every bar seen, exactly once, in order
    assert bot.bars_seen == 6
    errs = bot.store.events("network_error")
    assert len(errs) == 2 and errs[0]["data"]["retry_bar"] is True
    assert len(bot.store.events("network_ok")) == 1
    assert 5.0 in sleeps                                   # paused before retrying
    assert bot.store.get("fsm_state") == "stopped"         # ended normally, not a crash


def test_error_after_the_strategy_saw_the_bar_does_not_replay_it():
    bot, strat = _bot(PaperBroker(Model(), 100_000))
    bot.start()
    bar = flat(1)[0]
    orig = strat.on_bar

    def on_bar(b, s):
        orig(b, s)
        raise RESET                                       # e.g. a stop modify that could not connect
    strat.on_bar = on_bar
    assert bot.try_step(bar) is True                       # done with this bar: no double signal
    assert bot.store.events("network_error")[0]["data"]["retry_bar"] is False


def test_other_errors_still_crash():
    class Broken(PaperBroker):
        def account(self):
            raise ValueError("a real bug")
    bot, _ = _bot(Broken(Model(), 100_000))
    with pytest.raises(ValueError):
        run_together([(bot, ReplayFeed(flat(3)))], sleep=lambda s: None)


# ----------------------------------------------------------- supervisor
class Runs:
    def __init__(self, *outcomes):
        self.outcomes, self.n = list(outcomes), 0

    def __call__(self):
        self.n += 1
        out = self.outcomes.pop(0)
        if out is not None:
            raise out


class BrokerAuthErrorLike(Exception):
    pass


BrokerAuthErrorLike.__name__ = "BrokerAuthError"


class _Err:
    def __init__(self, capsys):
        self.capsys, self.text = capsys, ""

    def getvalue(self):
        self.text += self.capsys.readouterr().err
        return self.text


@pytest.fixture
def stderr(capsys):
    return _Err(capsys)


def test_supervisor_restarts_after_a_crash_with_backoff(stderr):
    run, waits = Runs(ConnectionResetError(10054), OSError("down"), None), []
    assert launch.supervise(run, sleep=waits.append, clock=lambda: 0.0) == 0
    assert run.n == 3 and waits == [15.0, 30.0]
    assert stderr.getvalue().count('"bot_restarting"') == 2


def test_supervisor_does_not_restart_on_bad_credentials_or_when_disabled(stderr):
    waits = []
    assert launch.supervise(Runs(BrokerAuthErrorLike("401")), sleep=waits.append) == 1
    assert launch.supervise(Runs(BrokerAuthError("401")), sleep=waits.append) == 1
    assert launch.supervise(Runs(OSError("x")), restart=False, sleep=waits.append) == 1
    assert waits == [] and "credentials refused" in stderr.getvalue()


def test_supervisor_respects_stop_and_exit_codes(stderr):
    assert launch.supervise(Runs(KeyboardInterrupt()), sleep=lambda s: None) == 130
    assert "stopped_from_dashboard" in stderr.getvalue()
    assert launch.supervise(Runs(SystemExit(2)), sleep=lambda s: None) == 2
    assert launch.supervise(Runs(SystemExit(0)), sleep=lambda s: None) == 0

    def interrupted(s):
        raise KeyboardInterrupt                           # Stop pressed while waiting to restart
    assert launch.supervise(Runs(OSError("x")), sleep=interrupted) == 130


def test_supervisor_gives_up_after_too_many_quick_crashes(stderr):
    n = launch.MAX_RESTARTS + 1
    run, waits = Runs(*[OSError("x")] * n), []
    assert launch.supervise(run, sleep=waits.append, clock=lambda: 0.0) == 1
    assert run.n == n and len(waits) == launch.MAX_RESTARTS
    assert max(waits) == launch.MAX_DELAY and "giving up" in stderr.getvalue()


def test_a_healthy_hour_resets_the_backoff(stderr):
    run, waits = Runs(OSError("a"), OSError("b"), OSError("c"), None), []
    # clock is read at each start and at each crash; run 3 lasts two hours
    ticks = iter([0, 0, 0, 0, 0, 2 * launch.HEALTHY_AFTER, 0])
    assert launch.supervise(run, sleep=waits.append, clock=lambda: next(ticks)) == 0
    assert waits == [15.0, 30.0, 15.0]


def test_launch_main_parses_no_restart(tmp_path, stderr):
    script = tmp_path / "bot.py"
    script.write_text("raise OSError('network down')")
    assert launch.main(["--no-restart", str(script)]) == 1
    assert launch.main([]) == 2
