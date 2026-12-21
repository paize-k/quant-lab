"""Booking trades that OANDA closed while the bot was stopped."""

from __future__ import annotations

import sqlite3

import pytest

from quant_lab.core.live import StateStore
from quant_lab.core.live.types import Fill, FillKind
from quant_lab.dashboard import data as D
from quant_lab.forex.execution import sync_closes as S

CID = "EUR_USD-20261221T100000-1"


@pytest.fixture
def db(tmp_path):
    p = tmp_path / "forex_state.db"
    s = StateStore(p, "EUR_USD", source="oanda-practice")
    s.set(fsm_state="halted")
    s.db.execute("INSERT INTO brackets(client_id,bot,symbol,side,order_type,entry_price,stop,legs,open_legs,status,"
                 "risk_money,fill_price,tag,created,updated,source) VALUES(?,'EUR_USD','EUR_USD',1,'market',NULL,"
                 "1.06,'[[1000, 1.08], [1000, null]]','[0, 1]','open',20,1.07,'trend','2026-12-21T10:00:00+00:00',"
                 "'2026-12-21T10:00:00+00:00','oanda-practice')", (CID,))
    s.add_fill(Fill(CID, None, FillKind.ENTRY, 1, 2000, 1.07, __import__("datetime").datetime(2026, 12, 21, 10,
                    tzinfo=__import__("datetime").timezone.utc), 0.0, "100"))
    s.db.execute("INSERT INTO brackets(client_id,bot,symbol,side,order_type,entry_price,stop,legs,open_legs,status,"
                 "risk_money,fill_price,tag,created,updated,source) VALUES('still-open','EUR_USD','EUR_USD',1,"
                 "'market',NULL,1.06,'[[500, null]]','[0]','open',20,1.07,'','2026-12-21T11:00:00+00:00',"
                 "'2026-12-21T11:00:00+00:00','oanda-practice')")
    s.close()
    return p


def fake_oanda(path_seen=None):
    trades = {
        f"@{CID}:L0": {"state": "CLOSED", "initialUnits": "1000", "averageClosePrice": "1.08",
                       "closeTime": "2026-12-21T14:00:00.000000000Z", "realizedPL": "10.0", "financing": "-0.10",
                       "closingTransactionIDs": ["201"], "takeProfitOrder": {"state": "FILLED"}},
        f"@{CID}:L1": {"state": "CLOSED", "initialUnits": "1000", "averageClosePrice": "1.0747",
                       "closeTime": "2026-12-21T15:17:00.000000000Z", "realizedPL": "4.70", "financing": "-0.07",
                       "closingTransactionIDs": ["230"]},
        "@still-open:L0": {"state": "OPEN", "initialUnits": "500"},
    }
    calls = []

    def request(method, path, **kw):
        assert method == "GET"
        calls.append(path)
        return {"trade": trades[path.rsplit("/", 1)[1]]}
    request.calls = calls
    return request


def test_plan_finds_only_what_oanda_closed_and_changes_nothing(db):
    before = db.read_bytes()
    req = fake_oanda()
    items = S.plan(db, req)
    assert [x["client_id"] for x in items] == [CID]
    kinds = [f.kind for f in items[0]["fills"]]
    assert kinds == [FillKind.TARGET, FillKind.CLOSE]
    assert items[0]["realized"] == pytest.approx(14.53)
    assert all(c.startswith("/v3/accounts/{acct}/trades/@") for c in req.calls)
    assert "will be booked" in S.describe(items)[0]
    assert db.read_bytes() == before


def test_apply_books_the_trade_once_with_oanda_pnl(db):
    items = S.plan(db, fake_oanda())
    backup = S.apply(db, items)
    assert backup.is_file()
    t = D.trades(db, "EUR_USD")
    assert len(t) == 1 and t["net_pnl"].iloc[0] == pytest.approx(14.53)
    assert t["exit_reason"].iloc[0] == "close"
    assert list(D.open_positions(db, "EUR_USD")["client_id"]) == ["still-open"]
    ev = D.events(db, "EUR_USD", kinds=["trade_closed"])
    assert ev["data"].iloc[0]["synced_from_broker"] is True
    # running it again books nothing new (plan sees it closed; fills dedupe on OANDA's ids)
    assert S.plan(db, fake_oanda()) == []
    S.apply(db, items)
    assert len(D.trades(db, "EUR_USD")) == 1
    # the bot's own replay of OANDA's closing transaction is recognised as seen
    s = StateStore(db, "EUR_USD")
    assert s.has_fill(items[0]["fills"][1])
    s.close()
    # the backup still has the old state
    con = sqlite3.connect(backup)
    assert con.execute("SELECT status FROM brackets WHERE client_id=?", (CID,)).fetchone()[0] == "open"
    con.close()


def test_paper_orders_and_unreachable_legs_are_left_alone(db):
    con = sqlite3.connect(db)
    con.execute("UPDATE brackets SET source='paper-synthetic' WHERE client_id='still-open'")
    con.commit()
    con.close()

    def broken(method, path, **kw):
        raise RuntimeError("OANDA 404: no such trade")
    items = S.plan(db, broken)
    assert [x["client_id"] for x in items] == [CID] and items[0]["fills"] == []
    assert S.apply(db, items) is None
    assert "left alone" in S.describe(items)[0]
