"""SQLite persistence for a live bot (``futures_state.db`` / ``forex_state.db``).

Why SQLite: it is a single file, ships with Python, and every write is an
ACID transaction, so a crash mid-write leaves either the old row or the new
one, never half of each. WAL mode lets a dashboard read while the bot writes.

Tables
------
``kv``        bot-level state per bot: FSM state, trading day, day-start
              equity, loss streak, lockout reason.
``brackets``  every bracket the bot sent: side, stop, legs, status, risk.
``fills``     every execution the broker reported (the audit trail).
``trades``    one row per closed bracket with its net P&L.
``events``    JSON log of transitions, breaker trips and alerts.

``brackets`` and ``trades`` carry a ``source`` column saying where the run
traded (``oanda-practice``, ``paper-oanda-prices``, ``paper-synthetic``...),
so paper results can never be mistaken for broker results. Files made before
the column existed are upgraded in place (old rows get NULL).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from quant_lab.core.live.types import Fill, Leg, WorkingBracket

_SCHEMA = """
CREATE TABLE IF NOT EXISTS kv (
    bot TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL,
    PRIMARY KEY (bot, key));
CREATE TABLE IF NOT EXISTS brackets (
    client_id TEXT PRIMARY KEY, bot TEXT NOT NULL, symbol TEXT NOT NULL, side INTEGER NOT NULL,
    order_type TEXT NOT NULL, entry_price REAL, stop REAL NOT NULL, legs TEXT NOT NULL,
    open_legs TEXT NOT NULL, status TEXT NOT NULL, risk_money REAL NOT NULL DEFAULT 0,
    fill_price REAL, tag TEXT, created TEXT NOT NULL, updated TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS fills (
    id INTEGER PRIMARY KEY AUTOINCREMENT, client_id TEXT NOT NULL, leg INTEGER,
    kind TEXT NOT NULL, side INTEGER NOT NULL, qty REAL NOT NULL, price REAL NOT NULL,
    fee REAL NOT NULL, ts TEXT NOT NULL, broker_id TEXT, realized_pnl REAL);
CREATE TABLE IF NOT EXISTS trades (
    client_id TEXT PRIMARY KEY, bot TEXT NOT NULL, symbol TEXT NOT NULL, side INTEGER NOT NULL,
    qty REAL NOT NULL, entry_price REAL, exit_price REAL, gross_pnl REAL NOT NULL,
    fees REAL NOT NULL, net_pnl REAL NOT NULL, exit_reason TEXT, closed TEXT NOT NULL, tag TEXT);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT, bot TEXT NOT NULL, ts TEXT NOT NULL,
    level TEXT NOT NULL, kind TEXT NOT NULL, data TEXT NOT NULL);
"""

OPEN_STATUSES = ("pending", "open", "closing")
SOURCE_TABLES = ("brackets", "trades")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class StateStore:
    """One SQLite file can hold several bots (e.g. one per FX pair), keyed by
    ``bot``. That is what lets the forex exposure cap see every pair."""

    def __init__(self, path: Union[str, Path], bot: str, source: Optional[str] = None) -> None:
        self.path, self.bot, self.source = str(path), bot, source
        self.db = sqlite3.connect(self.path, isolation_level=None, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        if self.path != ":memory:":
            self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.executescript(_SCHEMA)
        for table in SOURCE_TABLES:                       # upgrade older files
            cols = {r["name"] for r in self.db.execute(f"PRAGMA table_info({table})")}
            if "source" not in cols:
                self.db.execute(f"ALTER TABLE {table} ADD COLUMN source TEXT")

    def close(self) -> None:
        self.db.close()

    def for_bot(self, bot: str) -> "StateStore":
        """Another bot's view of the same file (shares the connection)."""
        other = object.__new__(StateStore)
        other.path, other.bot, other.db, other.source = self.path, bot, self.db, self.source
        return other

    # ---------------------------------------------------------------- kv
    def get(self, key: str, default: Any = None) -> Any:
        row = self.db.execute("SELECT value FROM kv WHERE bot=? AND key=?", (self.bot, key)).fetchone()
        return json.loads(row["value"]) if row else default

    def set(self, **values: Any) -> None:
        with self.db:
            self.db.execute("BEGIN")
            for k, v in values.items():
                self.db.execute("INSERT INTO kv(bot, key, value) VALUES(?,?,?) "
                                "ON CONFLICT(bot, key) DO UPDATE SET value=excluded.value",
                                (self.bot, k, json.dumps(v, default=str)))

    # ----------------------------------------------------------- brackets
    def add_bracket(self, b: WorkingBracket, order_type: str, entry_price: Optional[float],
                    risk_money: float, tag: str = "") -> None:
        now = _now()
        legs = json.dumps([[l.qty, l.target] for l in b.legs])
        self.db.execute(
            "INSERT OR IGNORE INTO brackets(client_id, bot, symbol, side, order_type, entry_price, "
            "stop, legs, open_legs, status, risk_money, tag, created, updated, source) "
            "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (b.client_id, self.bot, b.symbol, b.side, order_type, entry_price, b.stop, legs,
             json.dumps(list(range(len(b.legs)))), "pending", risk_money, tag, now, now, self.source))

    def update_bracket(self, client_id: str, **fields: Any) -> None:
        if "open_legs" in fields:
            fields["open_legs"] = json.dumps(fields["open_legs"])
        cols = ", ".join(f"{k}=?" for k in fields) + ", updated=?"
        self.db.execute(f"UPDATE brackets SET {cols} WHERE client_id=?",
                        (*fields.values(), _now(), client_id))

    def bracket(self, client_id: str) -> Optional[Dict[str, Any]]:
        row = self.db.execute("SELECT * FROM brackets WHERE client_id=?", (client_id,)).fetchone()
        return _bracket_row(row) if row else None

    def open_brackets(self, all_bots: bool = False) -> List[Dict[str, Any]]:
        q = f"SELECT * FROM brackets WHERE status IN ({','.join('?' * len(OPEN_STATUSES))})"
        args: List[Any] = list(OPEN_STATUSES)
        if not all_bots:
            q += " AND bot=?"
            args.append(self.bot)
        return [_bracket_row(r) for r in self.db.execute(q + " ORDER BY created", args)]

    # -------------------------------------------------------------- fills
    def add_fill(self, f: Fill) -> None:
        self.db.execute("INSERT INTO fills(client_id, leg, kind, side, qty, price, fee, ts, broker_id, "
                        "realized_pnl) VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (f.client_id, f.leg, f.kind.value, f.side, f.qty, f.price, f.fee,
                         f.ts.isoformat(), f.broker_id, f.realized_pnl))

    def has_fill(self, f: Fill) -> bool:
        """True when this broker execution is already recorded for this order.
        Only fills carrying a broker id can be matched (paper fills have none)."""
        if not f.broker_id:
            return False
        return self.db.execute(
            "SELECT 1 FROM fills WHERE client_id=? AND broker_id=? AND kind=? AND leg IS ?",
            (f.client_id, f.broker_id, f.kind.value, f.leg)).fetchone() is not None

    def fills(self, client_id: str) -> List[Dict[str, Any]]:
        return [dict(r) for r in self.db.execute(
            "SELECT * FROM fills WHERE client_id=? ORDER BY id", (client_id,))]

    # ------------------------------------------------------------- trades
    def add_trade(self, **t: Any) -> None:
        t.setdefault("source", self.source)
        cols = ", ".join(t)
        self.db.execute(f"INSERT OR REPLACE INTO trades(bot, {cols}) VALUES(?{',?' * len(t)})",
                        (self.bot, *t.values()))

    def trades(self) -> List[Dict[str, Any]]:
        return [dict(r) for r in self.db.execute(
            "SELECT * FROM trades WHERE bot=? ORDER BY closed", (self.bot,))]

    # ------------------------------------------------------------- events
    def log_event(self, kind: str, level: str = "info", /, **data: Any) -> None:
        self.db.execute("INSERT INTO events(bot, ts, level, kind, data) VALUES(?,?,?,?,?)",
                        (self.bot, _now(), level, kind, json.dumps(data, default=str)))

    def events(self, kind: Optional[str] = None) -> List[Dict[str, Any]]:
        q, args = "SELECT * FROM events WHERE bot=?", [self.bot]
        if kind:
            q += " AND kind=?"
            args.append(kind)
        return [{**dict(r), "data": json.loads(r["data"])} for r in self.db.execute(q + " ORDER BY id", args)]


def _bracket_row(row: sqlite3.Row) -> Dict[str, Any]:
    d = dict(row)
    d["legs"] = [Leg(q, t) for q, t in json.loads(d["legs"])]
    d["open_legs"] = json.loads(d["open_legs"])
    return d
