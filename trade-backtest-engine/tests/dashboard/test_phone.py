"""Phone view: memecoin collector status, the password gate, read-only mode,
and the launcher refusing to expose the dashboard without a password."""

from __future__ import annotations

import os
import sqlite3
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from quant_lab.core.live import StateStore
from quant_lab.dashboard import auth as A
from quant_lab.dashboard import memecoin as MC

ROOT = Path(__file__).resolve().parents[2]
APP = str(ROOT / "src" / "quant_lab" / "dashboard" / "app.py")
UTC = timezone.utc
NOW = datetime(2026, 12, 21, 12, 0, tzinfo=UTC)

SCHEMA = """
CREATE TABLE tokens (mint TEXT PRIMARY KEY, symbol TEXT, graduated_at TEXT, state TEXT,
                     first_seen_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE snapshots (id INTEGER PRIMARY KEY, mint TEXT, ts TEXT, source TEXT);
CREATE TABLE events (id INTEGER PRIMARY KEY, ts TEXT NOT NULL, kind TEXT NOT NULL,
                     level TEXT NOT NULL DEFAULT 'info', data TEXT);
"""


def make_collector_db(path: Path, events, coins=(), now=NOW):
    con = sqlite3.connect(path)
    con.executescript(SCHEMA)
    for i, (age_s, kind, level) in enumerate(events):
        con.execute("INSERT INTO events (ts, kind, level) VALUES (?, ?, ?)",
                    ((now - timedelta(seconds=age_s)).isoformat(), kind, level))
    for i, (age_h, grad) in enumerate(coins):
        t = (now - timedelta(hours=age_h)).isoformat()
        con.execute("INSERT INTO tokens VALUES (?, 'X', ?, 'seen', ?, ?)", (f"m{i}", t if grad else None, t, t))
        con.execute("INSERT INTO snapshots (mint, ts, source) VALUES (?, ?, 'dexscreener')", (f"m{i}", t))
    con.commit()
    con.close()
    return path


def test_collector_running_and_counts(tmp_path):
    db = make_collector_db(tmp_path / "m.db",
                           [(3600, "collector_started", "info"), (900, "feed_disconnected", "warning"),
                            (120, "feed_connected", "info"), (60, "feed_heartbeat", "debug")],
                           coins=[(0.5, False), (2, True), (30, True)])
    s = MC.status(db, now=NOW)
    assert s["status"] == "running"
    assert (s["coins"], s["coins_1h"], s["coins_24h"], s["grads_24h"]) == (3, 1, 2, 1)
    assert s["snapshots"] == 3 and s["warnings_24h"] == 1 and s["last_warning"][1] == "feed_disconnected"
    assert s["started"] == NOW - timedelta(hours=1)


@pytest.mark.parametrize("events,expected", [
    ([(400, "feed_heartbeat", "debug")], "stopped"),                       # PC slept / crashed
    ([(400, "feed_heartbeat", "debug"), (30, "feed_disconnected", "warning")], "feed_down"),
    ([(4000, "feed_disconnected", "warning")], "stopped"),                 # retries stopped long ago
    ([(60, "feed_heartbeat", "debug"), (10, "collector_stopped", "info")], "stopped"),
    ([], "unknown"),
])
def test_collector_health_rules(tmp_path, events, expected):
    assert MC.status(make_collector_db(tmp_path / "m.db", events), now=NOW)["status"] == expected


def test_collector_missing_and_never_written(tmp_path):
    assert MC.status(tmp_path / "nope.db")["status"] == "missing"
    empty = tmp_path / "empty.db"
    sqlite3.connect(empty).close()
    assert MC.status(empty)["status"] == "unknown"


def test_collector_db_is_opened_read_only(tmp_path):
    db = make_collector_db(tmp_path / "m.db", [(10, "feed_heartbeat", "debug")])
    before = db.stat().st_mtime_ns
    MC.status(db, now=NOW)
    assert db.stat().st_mtime_ns == before


def test_default_db_is_the_sibling_clone(tmp_path, monkeypatch):
    monkeypatch.delenv("QL_MEMECOIN_DB", raising=False)
    work = tmp_path / "Quant Lab" / "trade-backtest-engine"
    work.mkdir(parents=True)
    assert MC.default_db(work) == tmp_path / "memecoin-lab" / "data" / "memecoin_lab.db"
    monkeypatch.setenv("QL_MEMECOIN_DB", str(tmp_path / "x.db"))
    assert MC.default_db(work) == tmp_path / "x.db"


def test_password_and_remember_key():
    pw = "correct horse battery"
    assert A.password_ok(pw, pw) and not A.password_ok("wrong", pw) and not A.password_ok("", pw)
    assert not A.password_ok(pw, None)
    k = A.remember_key(pw)
    assert pw not in k and A.key_ok(k, pw)
    assert not A.key_ok(k, pw + "!")          # changing the password logs old links out
    assert not A.key_ok(None, pw) and not A.key_ok(k, None)
    assert A.weak_reason(None) and A.weak_reason("short") and A.weak_reason(pw) is None


def test_launcher_refuses_phone_view_without_password(tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "QL_DASHBOARD_PASSWORD"}
    r = subprocess.run([sys.executable, str(ROOT / "run_dashboard.py"), "--phone"], cwd=tmp_path,
                       env={**env, "QL_DASHBOARD_PASSWORD": "short"}, capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "Not starting the phone view" in r.stderr


def test_launcher_binds_loopback_only():
    sys.path.insert(0, str(ROOT))
    import run_dashboard
    cmd = run_dashboard.build_command(8502, False, True)
    assert cmd[cmd.index("--server.address") + 1] == "127.0.0.1"


@pytest.fixture
def phone_env(tmp_path, monkeypatch):
    s = StateStore(tmp_path / "forex_donchian.db", "EUR_USD")
    s.set(fsm_state="flat", trading_day="2026-12-21")
    s.add_trade(client_id="oanda-1", symbol="EUR_USD", side=1, qty=1000, entry_price=1.1, exit_price=1.11,
                gross_pnl=11, fees=1, net_pnl=10, exit_reason="target", closed="2026-12-20T10:00:00+00:00", tag="")
    s.close()
    make_collector_db(tmp_path / "memecoin.db", [(10, "feed_heartbeat", "debug")], coins=[(0.2, False)],
                      now=datetime.now(UTC))
    monkeypatch.setenv("QL_DASHBOARD_DIR", str(tmp_path))
    monkeypatch.setenv("QL_DASHBOARD_READONLY", "1")
    monkeypatch.setenv("QL_DASHBOARD_PASSWORD", "correct horse battery")
    monkeypatch.setenv("QL_MEMECOIN_DB", str(tmp_path / "memecoin.db"))
    return tmp_path


def _text(at) -> str:
    return " ".join(m.value for m in at.markdown) + " ".join(h.value for h in at.get("html"))


def test_phone_view_asks_for_password_first(phone_env):
    at_mod = pytest.importorskip("streamlit.testing.v1")
    at = at_mod.AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 0 and "EUR_USD" not in _text(at)       # nothing shown before the password
    at.text_input[0].input("wrong password!")
    at.button[0].click()
    at.run()
    assert at.error and len(at.tabs) == 0
    at.text_input[0].input("correct horse battery")
    at.button[0].click()
    at.run()
    assert not at.exception and len(at.tabs) > 0
    assert at.query_params["key"] in (A.remember_key("correct horse battery"), [A.remember_key("correct horse battery")])


def test_phone_view_is_read_only_and_shows_collector(phone_env):
    at_mod = pytest.importorskip("streamlit.testing.v1")
    at = at_mod.AppTest.from_file(APP, default_timeout=60)
    at.query_params["key"] = A.remember_key("correct horse battery")
    at.run()
    assert not at.exception
    labels = [t.label for t in at.tabs]
    assert "Overview" in labels and "Control" not in labels
    text = _text(at)
    assert "Memecoin collector" in text and "Collecting" in text and "EUR_USD" in text and "+10.00" in text
    assert not any("Clear paper" in b.label for b in at.button)
