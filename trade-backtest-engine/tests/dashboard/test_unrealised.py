"""Unrealised P&L: OANDA's open-trade figures by bot order, the last-bar
estimate, and how the dashboard picks between them."""

from __future__ import annotations

import pandas as pd
import pytest

from quant_lab.core.live import StateStore
from quant_lab.dashboard import auth as A
from quant_lab.dashboard import unrealised as U


def held(*rows):
    return pd.DataFrame([{"client_id": c, "side": s, "fill": f, "open_qty": q, "status": "open"}
                         for c, s, f, q in rows])


def test_credentials_pick_the_sub_account_per_database():
    env = {"OANDA_API_TOKEN": "tok", "OANDA_ACCOUNT_ID": "main", "OANDA_DONCHIAN_ACCOUNT_ID": "don"}
    assert U.credentials("forex_donchian.db", env) == {"token": "tok", "account_id": "don"}
    assert U.credentials("forex_state.db", env)["account_id"] == "main"
    assert U.credentials("forex_gold.db", env) is None          # no gold sub-account set
    assert U.credentials("forex_paper.db", env) is None         # paper runs have no account
    assert U.credentials("forex_state.db", {"OANDA_ACCOUNT_ID": "x"}) is None


def test_oanda_legs_add_up_per_order_and_foreign_trades_are_ignored():
    calls = []

    def fake(method, path):
        calls.append((method, path))
        return {"trades": [
            {"id": "1", "unrealizedPL": "12.50", "clientExtensions": {"id": "EUR_USD-20261221T100000-1:L0"}},
            {"id": "2", "unrealizedPL": "-2.25", "clientExtensions": {"id": "EUR_USD-20261221T100000-1:L1"}},
            {"id": "3", "unrealizedPL": "99", "clientExtensions": {"id": "opened-by-hand"}},
            {"id": "4", "unrealizedPL": "5"},
        ]}
    out = U.oanda_open_pnl("t", "a", request=fake)
    assert out == {"EUR_USD-20261221T100000-1": pytest.approx(10.25)}
    assert calls == [("GET", "/v3/accounts/{acct}/openTrades")]     # read only


def test_estimate_signs_and_worked_example():
    h = held(("long", "long", 1.1000, 1000), ("short", "short", 1.1050, 2000), ("pending", "long", None, 500))
    est = U.estimate(h, 1.1025)
    assert est["long"] == pytest.approx(2.50)          # +1 x 0.0025 x 1,000
    assert est["short"] == pytest.approx(5.00)         # -1 x -0.0025 x 2,000
    assert "pending" not in est
    assert U.estimate(h, None) == {}


def test_attach_prefers_oanda_then_estimate_and_totals():
    h = held(("a", "long", 1.0, 10), ("b", "long", 1.0, 10), ("c", "long", 1.0, 10))
    out = U.attach(h, {"a": 7.0}, {"a": 1.0, "b": 2.0})
    assert list(out["open_pnl"]) [:2] == [7.0, 2.0] and pd.isna(out["open_pnl"].iloc[2])
    assert list(out["pnl_source"]) == ["oanda", "estimate", ""]
    t = U.total(out)
    assert t == {"pnl": 9.0, "estimated": True, "n": 3, "closed_at_broker": 0}
    assert U.total(U.attach(held(("a", "long", 1.0, 10)), {"a": 3.0}, {}))["estimated"] is False
    empty = U.attach(held().reindex(columns=["client_id", "side", "fill", "open_qty", "status"]), None, {})
    assert U.total(empty) == {"pnl": 0.0, "estimated": False, "n": 0, "closed_at_broker": 0}


def test_dashboard_shows_open_pnl_estimate_without_oanda(tmp_path, monkeypatch):
    at_mod = pytest.importorskip("streamlit.testing.v1")
    s = StateStore(tmp_path / "forex_state.db", "EUR_USD")
    s.set(fsm_state="in_position", trading_day="2026-12-21")
    s.db.execute("INSERT INTO brackets(client_id,bot,symbol,side,order_type,entry_price,stop,legs,open_legs,status,"
                 "risk_money,fill_price,tag,created,updated,source) VALUES('EUR_USD-1','EUR_USD','EUR_USD',1,"
                 "'market',NULL,1.09,'[[1000, 1.2]]','[0]','open',50,1.1,'trend','2026-12-21T10:00:00+00:00',"
                 "'2026-12-21T10:00:00+00:00','oanda')")
    s.log_event("bar", ts="2026-12-21T10:15:00+00:00", close=1.1025, signal="hold", state="in_position")
    s.close()
    monkeypatch.chdir(tmp_path)                      # no .env here, so no OANDA call
    monkeypatch.setenv("QL_DASHBOARD_DIR", str(tmp_path))
    monkeypatch.setenv("QL_DASHBOARD_READONLY", "1")
    monkeypatch.setenv("QL_DASHBOARD_PASSWORD", "correct horse battery")
    monkeypatch.setenv("QL_MEMECOIN_DB", str(tmp_path / "none.db"))
    monkeypatch.setattr(U, "find_env_file", lambda *a, **k: None)
    at = at_mod.AppTest.from_file(str(__import__("pathlib").Path(U.__file__).with_name("app.py")), default_timeout=60)
    at.query_params["key"] = A.remember_key("correct horse battery")
    at.run()
    assert not at.exception
    text = " ".join(h.value for h in at.get("html")) + " ".join(m.value for m in at.markdown)
    assert "Open P&amp;L" in text or "Open P&L" in text
    assert "+2.50" in text and "estimate, last bar" in text


def test_trade_closed_at_oanda_is_not_counted_as_open():
    """The EUR/USD hybrid case (21 Dec): the kill switch stopped the bot, OANDA
    then closed the trade, and the bot's file still says open."""
    h = held(("gone", "long", 1.1, 1000), ("live", "long", 1.1, 1000)).assign(source="oanda-practice")
    out = U.attach(h, {"live": 4.0}, {"gone": 19.03, "live": 3.0})
    assert list(out["pnl_source"]) == [U.CLOSED_AT_BROKER, "oanda"]
    assert U.total(out) == {"pnl": 4.0, "estimated": False, "n": 1, "closed_at_broker": 1}
    only_gone = U.attach(h.iloc[:1], {}, {"gone": 19.03})
    assert U.total(only_gone) == {"pnl": 0.0, "estimated": False, "n": 0, "closed_at_broker": 1}
    # OANDA not reachable: we can't tell, so keep the estimate
    assert list(U.attach(h, None, {"gone": 19.03, "live": 3.0})["pnl_source"]) == ["estimate", "estimate"]
    # paper orders are never judged against OANDA
    paper = h.assign(source="paper-synthetic")
    assert list(U.attach(paper, {}, {"gone": 1.0, "live": 2.0})["pnl_source"]) == ["estimate", "estimate"]


def test_account_map_matches_the_bot_launcher():
    """Every strategy with its own state file must map to the account env var
    run_forex_bot.py trades it on, or open P&L / sync would ask the wrong account."""
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    import run_forex_bot as R
    for strat in R.OWN_DB:
        db = R.default_db(strat, "forex_state.db")
        assert U.ACCOUNT_ENV.get(db) == R.DEFAULTS[strat][3], strat
    assert U.ACCOUNT_ENV["forex_state.db"] == R.FALLBACK[3]


@pytest.mark.parametrize("readonly", ["0", "1"])
@pytest.mark.parametrize("last_event", ["recent", "old"])
def test_closed_at_oanda_badge_renders_on_monitor_and_overview(tmp_path, monkeypatch, readonly, last_event):
    """Regression: the badge helper once ran before it was defined (NameError
    on the Monitor tab). Render both tabs with an order OANDA has closed."""
    from datetime import datetime, timedelta, timezone
    at_mod = pytest.importorskip("streamlit.testing.v1")
    s = StateStore(tmp_path / "forex_gold.db", "XAU_USD")
    s.set(fsm_state="in_position", trading_day="2026-12-21")
    s.db.execute("INSERT INTO brackets(client_id,bot,symbol,side,order_type,entry_price,stop,legs,open_legs,status,"
                 "risk_money,fill_price,tag,created,updated,source) VALUES('XAU_USD-1','XAU_USD','XAU_USD',-1,"
                 "'market',NULL,3662.9,'[[20, null]]','[0]','open',50,3642.54,'','2026-12-21T13:00:00+00:00',"
                 "'2026-12-21T13:00:00+00:00','oanda-practice')")
    s.close()
    if last_event == "recent":       # bot is live: event within the last bar
        s = StateStore(tmp_path / "forex_gold.db", "XAU_USD")
        s.log_event("bar", ts=datetime.now(timezone.utc).isoformat(), close=3618.2, signal="exit", state="in_position")
        s.close()
    else:                            # silent for a day: treated as not running
        con = __import__("sqlite3").connect(tmp_path / "forex_gold.db")
        old = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
        con.execute("INSERT INTO events(bot, ts, level, kind, data) VALUES('XAU_USD', ?, 'info', 'bar', "
                    "'{\"ts\": \"2026-12-20T13:00:00+00:00\", \"close\": 3618.2}')", (old,))
        con.commit(); con.close()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("QL_DASHBOARD_DIR", str(tmp_path))
    monkeypatch.setenv("QL_DASHBOARD_READONLY", readonly)
    monkeypatch.delenv("QL_DASHBOARD_PASSWORD", raising=False)
    monkeypatch.setenv("QL_MEMECOIN_DB", str(tmp_path / "none.db"))
    monkeypatch.setattr(U, "credentials", lambda db, env=None: {"token": "t", "account_id": "a"})
    monkeypatch.setattr(U, "oanda_open_pnl", lambda **k: {})          # OANDA: nothing open
    at = at_mod.AppTest.from_file(str(__import__("pathlib").Path(U.__file__).with_name("app.py")), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    text = " ".join(h.value for h in at.get("html")) + " ".join(m.value for m in at.markdown)
    want = "booking at next bar" if last_event == "recent" else "not recorded"
    assert text.count(want) >= 2                                     # Monitor card + Overview card
