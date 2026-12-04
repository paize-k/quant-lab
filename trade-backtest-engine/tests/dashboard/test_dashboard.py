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

from quant_lab.core.live import Fill, FillKind, StateStore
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
    s.db.execute("INSERT INTO brackets(client_id,bot,symbol,side,order_type,entry_price,stop,legs,open_legs,status,risk_money,fill_price,tag,created,updated) VALUES('EUR_USD-1','EUR_USD','EUR_USD',1,'market',NULL,1.09,"
                 "'[[1000, 1.11]]','[0]','open',50,1.1,'trend','2026-12-01T14:00:00+00:00',"
                 "'2026-12-01T14:15:00+00:00')")
    s.db.execute("INSERT INTO brackets(client_id,bot,symbol,side,order_type,entry_price,stop,legs,open_legs,status,risk_money,fill_price,tag,created,updated) VALUES('EUR_USD-0','EUR_USD','EUR_USD',-1,'market',NULL,1.2,"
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
    assert set(D.orders(db, "EUR_USD")["source"]) == {"unknown"}       # untagged, no fills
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
    assert c.db == "forex_state.db"
    assert forex_command(broker="paper", data="synthetic").db == "forex_synthetic.db"
    assert forex_command(broker="paper", data="oanda").db == "forex_paper.db"
    assert futures_command(broker="paper").db == "futures_paper.db"
    assert futures_command(broker="ib").db == "futures_state.db"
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



# ------------------------------------------------- sources and clean-up
def _mixed_db(tmp_path):
    """An OANDA practice trade, a paper replay trade (both tagged), plus the
    untagged rows an older version wrote: one with an OANDA transaction id,
    one paper fill, one unfilled replay order and one unfilled live order."""
    path = tmp_path / "forex_state.db"
    s = StateStore(path, "EUR_USD")
    ins = ("INSERT INTO brackets(client_id,bot,symbol,side,order_type,stop,legs,open_legs,status,"
           "risk_money,created,updated,source) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)")
    rows = [("EUR_USD-20261202T140000-5", "closed", "2026-12-02T14:00:05+00:00", "oanda-practice"),
            ("EUR_USD-20260213T100000-9", "closed", "2026-12-02T20:50:00+00:00", "paper-synthetic"),
            ("EUR_USD-20261201T100000-1", "closed", "2026-12-01T10:00:03+00:00", None),   # OANDA fill
            ("EUR_USD-20260212T100000-2", "closed", "2026-12-02T20:49:00+00:00", None),   # paper fill
            ("EUR_USD-20260211T100000-3", "cancelled", "2026-12-02T20:48:00+00:00", None),  # replay, no fill
            ("EUR_USD-20261202T150000-4", "rejected", "2026-12-02T15:00:02+00:00", None),   # live, no fill
            ("EUR_USD-20260210T100000-7", "open", "2026-12-02T20:47:00+00:00", "paper-synthetic")]
    for cid, status, created, src in rows:
        s.db.execute(ins, (cid, "EUR_USD", "EUR_USD", 1, "market", 1.0, "[[1000, 1.2]]", "[0]", status, 10,
                           created, created, src))
    t = datetime(2026, 12, 1, tzinfo=UTC)
    s.add_fill(Fill("EUR_USD-20261201T100000-1", None, FillKind.ENTRY, 1, 1000, 1.08, t, 0.0, "4711"))
    s.add_fill(Fill("EUR_USD-20260212T100000-2", None, FillKind.ENTRY, 1, 1000, 1.08, t, 0.0, ""))
    for cid, pnl, src in [("EUR_USD-20261202T140000-5", 12.0, "oanda-practice"),
                          ("EUR_USD-20260213T100000-9", -800.0, "paper-synthetic"),
                          ("EUR_USD-20261201T100000-1", 5.0, None),
                          ("EUR_USD-20260212T100000-2", -30.0, None)]:
        s.add_trade(client_id=cid, symbol="EUR_USD", side=1, qty=1000, entry_price=1.08, exit_price=1.09,
                    gross_pnl=pnl, fees=0.0, net_pnl=pnl, exit_reason="target",
                    closed="2026-12-02T10:00:00+00:00", tag="", source=src)
        s.log_event("trade_closed", client_id=cid, net_pnl=pnl)
    s.log_event("transition", old="flat", new="stopped")
    s.close()
    return path


def test_classify_tagged_and_untagged_rows(tmp_path):
    src = D.classify(_mixed_db(tmp_path))
    assert src["EUR_USD-20261202T140000-5"] == "oanda-practice"
    assert src["EUR_USD-20260213T100000-9"] == "paper-synthetic"
    assert src["EUR_USD-20261201T100000-1"] == "broker-untagged"
    assert src["EUR_USD-20260212T100000-2"] == "paper-untagged"
    assert src["EUR_USD-20260211T100000-3"] == "replay-untagged"
    assert src["EUR_USD-20261202T150000-4"] == "unknown"


def test_views_keep_paper_out_of_broker_results(tmp_path):
    db = _mixed_db(tmp_path)
    t = D.trades(db, "EUR_USD")
    assert D.summary(D.in_view(t, D.VIEW_BROKER))["net_pnl"] == pytest.approx(17.0)
    assert D.summary(D.in_view(t, D.VIEW_PAPER))["net_pnl"] == pytest.approx(-830.0)
    assert len(D.in_view(t, D.VIEW_ALL)) == 4
    broker_orders = D.in_view(D.orders(db, "EUR_USD"), D.VIEW_BROKER)
    assert "EUR_USD-20261202T150000-4" in set(broker_orders["client_id"])   # unknown stays visible


def test_clear_paper_results_backs_up_and_never_touches_broker_rows(tmp_path):
    db = _mixed_db(tmp_path)
    assert sorted(D.paper_results(db)) == ["EUR_USD-20260211T100000-3", "EUR_USD-20260212T100000-2",
                                           "EUR_USD-20260213T100000-9"]       # not the open one
    res = D.clear_paper_results(db, "EUR_USD")
    assert (res["orders"], res["trades"], res["fills"], res["events"]) == (3, 2, 1, 2)
    left = set(D.orders(db)["client_id"])
    assert left == {"EUR_USD-20261202T140000-5", "EUR_USD-20261201T100000-1",
                    "EUR_USD-20261202T150000-4", "EUR_USD-20260210T100000-7"}
    assert D.summary(D.trades(db))["net_pnl"] == pytest.approx(17.0)
    assert len(D.events(db, kinds=["transition"])) == 1                  # unrelated events kept
    backup = Path(res["backup"])
    assert backup.exists() and len(D.trades(backup)) == 4                 # full copy before deleting
    assert D.clear_paper_results(db)["orders"] == 0                       # nothing left to clear


def test_store_upgrades_old_files_and_tags_rows(tmp_path):
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.executescript("CREATE TABLE trades (client_id TEXT PRIMARY KEY, bot TEXT NOT NULL, symbol TEXT NOT NULL, "
                      "side INTEGER NOT NULL, qty REAL NOT NULL, entry_price REAL, exit_price REAL, "
                      "gross_pnl REAL NOT NULL, fees REAL NOT NULL, net_pnl REAL NOT NULL, exit_reason TEXT, "
                      "closed TEXT NOT NULL, tag TEXT);")
    con.close()
    s = StateStore(path, "EUR_USD", source="oanda-practice")
    s.add_trade(client_id="x", symbol="EUR_USD", side=1, qty=1, entry_price=1, exit_price=1, gross_pnl=0,
                fees=0, net_pnl=0, exit_reason="", closed="2026-12-02T00:00:00+00:00", tag="")
    assert s.trades()[0]["source"] == "oanda-practice"
    assert s.for_bot("GBP_USD").source == "oanda-practice"
    s.close()


def test_db_defaults_match_the_scripts():
    sys.path.insert(0, str(ROOT))
    import run_forex_bot
    import run_futures_bot
    from quant_lab.dashboard.processes import FOREX_DBS, FUTURES_DBS
    for (broker, data), db in FOREX_DBS.items():
        assert run_forex_bot.MODES[(broker, data, False)][0] == db
    assert FUTURES_DBS["paper"] == run_futures_bot.PAPER_DB
    assert FUTURES_DBS["ib"] == run_futures_bot.DEFAULT_DB


def test_donchian_defaults_match_the_script():
    sys.path.insert(0, str(ROOT))
    import run_forex_bot
    from quant_lab.dashboard.processes import DONCHIAN_PAIRS, FOREX_DBS, forex_command, forex_default_db
    for strat in ("hybrid", "donchian"):
        for (broker, data), mode_db in FOREX_DBS.items():
            assert forex_default_db(strat, broker, data) == run_forex_bot.default_db(strat, mode_db)
    cmd = forex_command(DONCHIAN_PAIRS, "donchian", broker="oanda")
    assert cmd.db == "forex_donchian.db" and len(cmd.symbols) == 7
    assert "--granularity H4" in " ".join(cmd.args) and "--strategy donchian" in " ".join(cmd.args)
    assert forex_command(DONCHIAN_PAIRS, "donchian", broker="oanda", kill=True).db == "forex_donchian.db"


def test_blocked_entries_group_reasons_by_family(tmp_path):
    s = StateStore(tmp_path / "b.db", "EUR_USD")
    s.log_event("entry_blocked", reason="macro: high-impact news (US NFP)", signal="enter_long")
    s.log_event("filter_blocked", filter="macro: COT extreme", side="short")
    s.log_event("entry_blocked", reason="session/blocked window")
    s.log_event("macro_block", pair="EUR_USD", side="long", filter="carry", reason="rate gap -1.2% against trade")
    s.log_event("breaker", "warning", reason="daily_loss")        # not a blocked signal
    s.close()
    b = D.blocked_entries(tmp_path / "b.db", "EUR_USD")
    assert len(b) == 4
    assert list(b["family"]) == ["carry", "session/blocked window", "macro: COT extreme", "macro"]
    assert b.loc[0, "reason"] == "rate gap -1.2% against trade" and b.loc[0, "signal"] == "long"


# ------------------------------------------------- position labels (4 Dec 2026)
def _shared_account_db(tmp_path):
    """forex_orb.db as the shared-account bug left it on 4 Dec 2026: NAS100's
    close copied into SPX500's log, SPX500 'flat' with its short still open."""
    from quant_lab.core.live import Leg, WorkingBracket
    path = tmp_path / "forex_orb.db"
    nas = StateStore(path, "NAS100_USD", "oanda-practice")
    spx = nas.for_bot("SPX500_USD")
    nas.add_bracket(WorkingBracket("NAS-1", "NAS100_USD", -1, 27267.65, [Leg(1.0, 26364.0)]), "market", None, 301.85, "idx_orb")
    spx.add_bracket(WorkingBracket("SPX-1", "SPX500_USD", -1, 7374.4, [Leg(9.0, 7210.9)]), "market", None, 492.3, "idx_orb")
    nas.update_bracket("NAS-1", status="closed", fill_price=26973.6, open_legs=[])
    spx.update_bracket("SPX-1", status="open", fill_price=7319.5)
    t = datetime(2026, 12, 4, 14, 50, tzinfo=UTC)
    for f in (Fill("NAS-1", None, FillKind.ENTRY, -1, 1.0, 26973.6, t, broker_id="5"),
              Fill("SPX-1", None, FillKind.ENTRY, -1, 9.0, 7319.5, t, broker_id="9"),
              Fill("NAS-1", 0, FillKind.CLOSE, 1, 1.0, 26869.5, t + timedelta(hours=6), broker_id="13", realized_pnl=79.33),
              Fill("NAS-1", 0, FillKind.CLOSE, 1, 1.0, 26869.5, t + timedelta(hours=6), broker_id="13", realized_pnl=79.33)):
        nas.add_fill(f)
    nas.add_trade(client_id="NAS-1", symbol="NAS100_USD", side=-1, qty=1.0, entry_price=26973.6, exit_price=26869.5,
                  gross_pnl=158.66, fees=0.0, net_pnl=158.66, exit_reason="signal", closed=(t + timedelta(hours=6)).isoformat(), tag="")
    spx.log_event("trade_closed", client_id="NAS-1", net_pnl=79.33)
    nas.set(fsm_state="flat")
    spx.set(fsm_state="flat")
    nas.close()
    return path


def test_card_label_comes_from_open_trades_not_the_state_flag(tmp_path):
    db = _shared_account_db(tmp_path)
    spx, nas = D.open_positions(db, "SPX500_USD"), D.open_positions(db, "NAS100_USD")
    assert D.position_label(spx) == {"style": "primary", "text": "Short 9 @ 7319.5", "n": 1}
    assert D.position_label(nas)["text"] == "Flat"
    assert "trade is open" in D.state_mismatch("flat", spx)
    assert D.state_mismatch("flat", nas) is None and D.state_mismatch("stopped", spx) is None
    assert "no trade is open" in D.state_mismatch("in_position", nas)


def test_position_label_pending_and_closing():
    import pandas as pd
    row = {"side": "long", "fill": 1.1, "open_qty": 1000.0}
    assert D.position_label(pd.DataFrame([{**row, "status": "pending"}]))["text"] == "Entry pending"
    assert D.position_label(pd.DataFrame([{**row, "status": "closing"}]))["text"] == "Closing"
    assert D.position_label(pd.DataFrame([{**row, "status": "open"}] * 2))["text"] == "2 positions"


def test_chart_fills_are_the_bots_own_and_counted_once(tmp_path):
    db = _shared_account_db(tmp_path)
    nas = D.fills(db, "NAS100_USD")
    assert list(nas["kind"]) == ["entry", "close"]           # the copied close is shown once
    assert list(D.fills(db, "SPX500_USD")["kind"]) == ["entry"]


def test_repair_removes_copies_and_fixes_pnl(tmp_path):
    from quant_lab.core.live.repair import describe, repair
    db = _shared_account_db(tmp_path)
    look = repair(db)                                         # dry run changes nothing
    assert look["backup"] is None and len(D.fills(db, "NAS100_USD")) == 2
    assert len(look["duplicate_fills"]) == 1 and len(look["stray_events"]) == 1
    assert look["out_of_sync"] == [{"bot": "SPX500_USD", "state": "flat", "open_trades": 1}]
    done = repair(db, apply=True)
    assert Path(done["backup"]).is_file()
    assert D.trades(db, "NAS100_USD")["net_pnl"].tolist() == [pytest.approx(79.33)]
    assert D.events(db, "SPX500_USD", kinds=["trade_closed"]).empty
    again = repair(db, apply=True)
    assert again["backup"] is None and not again["trades"]
    assert any("restart" in line for line in describe(again))


def test_repair_ignores_a_file_that_is_not_a_bot_database(tmp_path):
    from quant_lab.core.live.repair import repair
    other = tmp_path / "other.db"
    sqlite3.connect(other).close()
    assert repair(other, apply=True) == {"duplicate_fills": [], "stray_events": [], "trades": [],
                                         "out_of_sync": [], "backup": None}
