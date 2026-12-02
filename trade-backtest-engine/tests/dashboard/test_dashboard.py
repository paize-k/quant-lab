"""Dashboard: read-only data views, command building, and start/stop of a real
child process (a tiny fake bot script, so no broker or network is needed)."""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from quant_lab.core.live import StateStore
from quant_lab.dashboard import data as D
from quant_lab.dashboard.processes import (
    FOREX_STRATEGIES, FUTURES_STRATEGIES, BotManager, CommandError, forex_command, futures_command,
)

ROOT = Path(__file__).resolve().parents[2]
UTC = timezone.utc


@pytest.fixture
def db(tmp_path):
    """A state file as two forex bots would leave it."""
    path = tmp_path / "forex_state.db"
    s = StateStore(path, "EUR_USD")
    s.set(fsm_state="in_position", trading_day="2026-12-01", loss_streak=1, bars_seen=40,
          last_bar_ts="2026-12-01T15:00:00+00:00")
    s.db.execute("INSERT INTO brackets VALUES('EUR_USD-1','EUR_USD','EUR_USD',1,'market',NULL,1.09,"
                 "'[[1000, 1.11]]','[0]','open',50,1.1,'trend','2026-12-01T14:00:00+00:00',"
                 "'2026-12-01T14:15:00+00:00')")
    s.db.execute("INSERT INTO brackets VALUES('EUR_USD-0','EUR_USD','EUR_USD',-1,'market',NULL,1.2,"
                 "'[[1000, 1.0]]','[0]','rejected',50,NULL,'','2026-11-30T14:00:00+00:00',"
                 "'2026-11-30T14:00:00+00:00')")
    for i, pnl in enumerate([30.0, -10.0, 25.0]):
        s.add_trade(client_id=f"t{i}", symbol="EUR_USD", side=1, qty=1000, entry_price=1.1,
                    exit_price=1.101, gross_pnl=pnl + 1, fees=1.0, net_pnl=pnl, exit_reason="target",
                    closed=f"2026-12-0{i + 1}T10:00:00+00:00", tag="")
    s.log_event("order_rejected", "error", client_id="EUR_USD-0", error="price moved")
    s.log_event("entry_blocked", reason="session/blocked window")
    s.log_event("reconciled", state="flat")
    s.log_event("bar", ts="2026-12-01T14:45:00+00:00", close=1.1, signal="hold", state="flat")
    s.log_event("bar", ts="2026-12-01T15:00:00+00:00", close=1.101, signal="enter_long", state="flat")
    g = s.for_bot("GBP_USD")
    g.set(fsm_state="stopped")
    s.close()
    return path


def test_lists_bots_and_reads_state(db):
    assert D.list_bots(db) == ["EUR_USD", "GBP_USD"]
    kv = D.kv(db, "EUR_USD")
    assert kv["fsm_state"] == "in_position" and kv["bars_seen"] == 40
    assert D.last_activity(db, "EUR_USD").tzinfo is not None


def test_missing_db_is_empty_not_an_error(tmp_path):
    missing = tmp_path / "nope.db"
    assert D.list_bots(missing) == [] and D.trades(missing).empty and D.events(missing).empty
    assert not missing.exists()                      # reading never creates the file


def test_dashboard_cannot_write(db):
    con = D.connect_ro(db)
    with pytest.raises(sqlite3.OperationalError):
        con.execute("DELETE FROM trades")
    con.close()


def test_trades_summary_and_equity_curve(db):
    t = D.trades(db, "EUR_USD")
    m = D.summary(t, day_start=datetime(2026, 12, 2, tzinfo=UTC))
    assert m["trades"] == 3 and m["net_pnl"] == pytest.approx(45.0)
    assert m["win_rate"] == pytest.approx(2 / 3)
    assert m["profit_factor"] == pytest.approx(55 / 10)
    assert m["today_pnl"] == pytest.approx(15.0)     # trades closed on 2 and 3 Dec
    eq = D.equity_curve(t)
    assert list(eq["equity"]) == [30.0, 20.0, 45.0]
    assert list(eq["drawdown"]) == [0.0, -10.0, 0.0]


def test_positions_orders_problems_bars(db):
    pos = D.open_positions(db, "EUR_USD")
    assert list(pos["client_id"]) == ["EUR_USD-1"] and pos.loc[0, "side"] == "long"
    assert pos.loc[0, "open_qty"] == 1000 and pos.loc[0, "targets"] == "1.11"
    assert list(D.orders(db, "EUR_USD")["status"]) == ["open", "rejected"]
    kinds = set(D.problems(db, "EUR_USD")["kind"])
    assert kinds == {"order_rejected", "entry_blocked"}
    b = D.bars(db, "EUR_USD")
    assert list(b["close"]) == [1.1, 1.101]
    assert list(D.signals(db, "EUR_USD")["signal"]) == ["enter_long"]


def test_paper_accounts_and_reports(tmp_path, db):
    (tmp_path / "forex_state_EUR_USD_paper.json").write_text(json.dumps(
        {"balance": 99_500.0, "brackets": {}, "fills": [],
         "last": {"EUR_USD": {"ts": "2026-12-01T15:00:00+00:00", "close": 1.101}}}))
    acc = D.paper_accounts(tmp_path, db)
    assert acc["EUR_USD"]["balance"] == 99_500.0 and acc["EUR_USD"]["last_close"] == 1.101
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "a.html").write_text("<html></html>")
    assert [p.name for p in D.list_reports(tmp_path)] == ["a.html"]
    assert [p.name for p in D.find_state_dbs(tmp_path)] == ["forex_state.db"]


# ------------------------------------------------------------- commands
def test_forex_command():
    c = forex_command("eur_usd, GBP_USD", "hybrid", "oanda", "synthetic")
    assert c.symbols == ["EUR_USD", "GBP_USD"]
    assert c.args[:6] == ["--pairs", "EUR_USD,GBP_USD", "--strategy", "hybrid", "--broker", "oanda"]
    assert "--data" in c.args and c.args[c.args.index("--data") + 1] == "oanda"   # never synthetic
    assert "--live" not in c.args and "--balance" not in c.args
    assert forex_command(kill=True).args[-1] == "--kill"


@pytest.mark.parametrize("bad", ["EURUSD", "EUR_USD; del *", "", "../x"])
def test_forex_command_rejects_bad_pairs(bad):
    with pytest.raises(CommandError):
        forex_command(bad)


def test_command_rejects_bad_choices_and_db_paths():
    with pytest.raises(CommandError):
        forex_command(strategy="martingale")
    with pytest.raises(CommandError):
        futures_command(symbol="ES")
    with pytest.raises(CommandError):
        forex_command(db="../other/forex_state.db")


def test_futures_command():
    c = futures_command("MES", "orb", "ib", ib_port=4001)
    assert c.args[c.args.index("--ib-port") + 1] == "4001" and "--days" not in c.args
    p = futures_command("MNQ", broker="paper", days=5)
    assert p.args[p.args.index("--days") + 1] == "5"


def test_strategy_lists_match_the_scripts():
    sys.path.insert(0, str(ROOT))
    import run_forex_bot
    import run_futures_bot
    assert set(FOREX_STRATEGIES) == set(run_forex_bot.STRATEGIES)
    assert set(FUTURES_STRATEGIES) == set(run_futures_bot.STRATEGIES)


# ------------------------------------------------------- start and stop
FAKE_BOT = r'''
import sys, time, json
print(json.dumps({"event": "started", "argv": sys.argv[1:]}), flush=True)
try:
    while True:
        time.sleep(0.05)
except KeyboardInterrupt:
    print(json.dumps({"event": "clean_stop"}), flush=True)
    raise
'''


@pytest.fixture
def mgr(tmp_path):
    (tmp_path / "run_forex_bot.py").write_text(FAKE_BOT)
    return BotManager(tmp_path)


def _wait(pred, timeout=10.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.05)
    return False


def test_start_stop_cleanly_and_log(mgr):
    run = mgr.start(forex_command("EUR_USD"))
    assert _wait(lambda: "started" in mgr.log_tail(run))
    assert [r.running for r in mgr.runs()] == [True]
    with pytest.raises(CommandError, match="already running"):
        mgr.start(forex_command("GBP_USD,EUR_USD"))
    mgr.stop(run.id, timeout=10)
    log = mgr.log_tail(run)
    assert "clean_stop" in log and "stopped_from_dashboard" in log    # Ctrl+C path, not a hard kill
    r = mgr.runs()[0]
    assert not r.running and r.stopped
    assert mgr.forget_stopped() == 1 and mgr.runs() == []


def test_runs_survive_a_dashboard_restart(mgr, tmp_path):
    run = mgr.start(forex_command("EUR_USD"))
    try:
        fresh = BotManager(tmp_path)                   # a new dashboard session
        assert [(r.id, r.running) for r in fresh.runs()] == [(run.id, True)]
    finally:
        mgr.stop(run.id, timeout=10)


@pytest.mark.skipif(os.name == "nt", reason="POSIX zombie check")
def test_exited_process_is_marked_stopped(tmp_path):
    (tmp_path / "run_forex_bot.py").write_text("print('done')")
    m = BotManager(tmp_path)
    m.start(forex_command("EUR_USD"))
    assert _wait(lambda: not m.runs()[0].running)
    assert m.runs()[0].exit_code == 0


def test_pretty_log():
    from quant_lab.dashboard.processes import pretty_log
    line = ('{"ts": "2026-12-02T20:55:09.93+00:00", "level": "INFO", "logger": "x", "bot": "MES", '
            '"event": "fill", "price": 5000.25}\nTraceback (most recent call last):')
    assert pretty_log(line).splitlines() == ["20:55:09 INFO     fill price=5000.25",
                                             "Traceback (most recent call last):"]
