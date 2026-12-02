import json
from datetime import timedelta

import pytest

from quant_lab.core.live import (
    BotState, BreakerConfig, CircuitBreakers, IllegalTransition, StateMachine, StateStore, WebhookAlerter,
)
from quant_lab.core.live.alerts import JsonFormatter
from quant_lab.core.live.types import Leg, WorkingBracket
from tests.live.conftest import T0


def test_state_machine_allows_lifecycle_and_rejects_shortcuts():
    seen = []
    fsm = StateMachine(on_change=lambda a, b, r: seen.append((a.value, b.value)))
    for s in (BotState.RECONCILING, BotState.FLAT, BotState.ENTRY_PENDING, BotState.IN_POSITION,
              BotState.EXITING, BotState.FLAT):
        fsm.transition(s)
    assert seen[-1] == ("exiting", "flat")
    fsm.transition(BotState.ENTRY_PENDING)
    fsm.transition(BotState.IN_POSITION)
    with pytest.raises(IllegalTransition):
        fsm.transition(BotState.ENTRY_PENDING)      # no stacking entries on an open position
    fsm.transition(BotState.HALTED)
    with pytest.raises(IllegalTransition):
        fsm.transition(BotState.FLAT)               # a halt needs a human (restart)


def test_store_round_trip_and_shared_file(tmp_path):
    s = StateStore(tmp_path / "x.db", "EUR_USD")
    s.set(fsm_state="flat", loss_streak=2)
    s.add_bracket(WorkingBracket("c1", "EUR_USD", 1, 1.09, [Leg(1000, 1.12)]), "market", None, 50.0)
    s.update_bracket("c1", status="open", fill_price=1.1, open_legs=[0])
    other = s.for_bot("GBP_USD")
    assert other.get("loss_streak") is None
    assert [b["client_id"] for b in other.open_brackets(all_bots=True)] == ["c1"]
    s.close()
    again = StateStore(tmp_path / "x.db", "EUR_USD")      # survives a restart
    assert again.get("loss_streak") == 2
    b = again.bracket("c1")
    assert b["status"] == "open" and b["legs"][0].target == 1.12 and b["fill_price"] == 1.1


def test_daily_loss_and_streak_breakers_reset_next_day():
    s = StateStore(":memory:", "b")
    br = CircuitBreakers(BreakerConfig(max_daily_loss=0.02, max_consecutive_losses=3), s)
    assert not br.on_bar(T0, 100_000)
    assert not br.on_bar(T0 + timedelta(hours=1), 98_100)
    assert br.on_bar(T0 + timedelta(hours=2), 98_000)            # -2.0%
    assert br.entry_block() == "daily_loss"
    br.on_bar(T0 + timedelta(days=1), 98_000)                    # new day: reset
    assert br.entry_block() is None
    assert not br.on_trade_closed(-1) and not br.on_trade_closed(-1)
    assert not br.on_trade_closed(+1)                            # a win resets the streak
    for _ in range(2):
        br.on_trade_closed(-1)
    assert br.on_trade_closed(-1) and br.entry_block() == "loss_streak"
    assert [e["data"]["reason"] for e in s.events("breaker_trip")] == ["daily_loss", "loss_streak"]


def test_stale_feed_blocks_then_clears():
    s = StateStore(":memory:", "b")
    br = CircuitBreakers(BreakerConfig(stale_feed_seconds=2.0), s)
    assert not br.check_feed(T0, T0 - timedelta(seconds=1.5))
    assert br.check_feed(T0, T0 - timedelta(seconds=2.5)) and br.entry_block() == "stale_feed"
    assert not br.check_feed(T0, T0) and br.entry_block() is None
    assert [e["kind"] for e in s.events()] == ["feed_stale", "feed_recovered"]


def test_json_log_lines_and_webhook_never_raises():
    import logging
    rec = logging.LogRecord("x", logging.WARNING, "", 0, "breaker", None, None)
    rec.fields = {"bot": "MES", "event": "breaker", "reason": "daily_loss"}
    line = json.loads(JsonFormatter().format(rec))
    assert line["level"] == "WARNING" and line["reason"] == "daily_loss"

    sent = []
    ok = WebhookAlerter("https://hooks.example/x", post=lambda url, body: sent.append(json.loads(body)))
    assert not ok.send("info", "quiet")                          # below min level
    assert ok.send("error", "boom", bot="MES") and sent[0]["text"] == "boom"

    def fail(url, body):
        raise OSError("network down")
    bad = WebhookAlerter("https://hooks.example/x", post=fail)
    assert bad.send("critical", "boom") is False and bad.failures == 1
