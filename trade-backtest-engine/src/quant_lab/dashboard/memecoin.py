"""Is the memecoin collector alive? Read-only status for the dashboard.

The collector lives in a separate repo (paize-k/memecoin-lab) and writes one
SQLite file, ``memecoin-lab/data/memecoin_lab.db``. This module only reads it
(SQLite ``mode=ro``), so the dashboard can never change the collector's data.

The file is big (gigabytes), so every query here is cheap on purpose:

* the newest rows are found by ``ORDER BY id DESC LIMIT n``, which walks the
  primary key backwards instead of scanning the table;
* row totals use ``MAX(id)`` rather than ``COUNT(*)`` (ids are only added,
  never reused, so the largest id is the number of rows ever written);
* only the ``tokens`` table (one row per coin, tens of thousands) is scanned.

Health comes from the feed's own heartbeat: while the live feed is connected
the collector writes a ``feed_heartbeat`` event every 60 seconds. Same rule as
the daily report (memecoin_lab.reports.daily): a gap over 150 s means down.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Union

PathLike = Union[str, Path]

ALIVE = {"feed_connected", "feed_heartbeat"}
DOWN = {"feed_disconnected", "feed_silent"}
MAX_BEAT_GAP = timedelta(seconds=150)
# The feed retries at least once a minute (backoff caps at 60 s), logging each
# failure; a disconnect older than this with
# nothing after it means the program itself has gone.
RETRY_WINDOW = timedelta(minutes=5)

# status -> (badge style, label shown on the card)
STATUS = {
    "running": ("success", "Collecting"),
    "feed_down": ("warning", "Feed down, retrying"),
    "stopped": ("danger", "Stopped"),
    "missing": ("neutral", "No database found"),
    "unknown": ("neutral", "No events yet"),
}


def default_db(workdir: PathLike) -> Path:
    """``QL_MEMECOIN_DB`` if set, else the sibling memecoin-lab clone.

    On Praise's PC ``workdir`` is ``Documents/Quant Lab/trade-backtest-engine``
    and the collector is ``Documents/memecoin-lab``, so two folders up."""
    env = os.environ.get("QL_MEMECOIN_DB")
    if env:
        return Path(env).expanduser()
    return Path(workdir).resolve().parents[1] / "memecoin-lab" / "data" / "memecoin_lab.db"


def _ts(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    try:
        t = datetime.fromisoformat(s.replace("Z", "+00:00"))
    except ValueError:
        return None
    return t if t.tzinfo else t.replace(tzinfo=timezone.utc)


def _connect(db: Path) -> Optional[sqlite3.Connection]:
    if not db.is_file():
        return None
    con = sqlite3.connect(f"{db.resolve().as_uri()}?mode=ro", uri=True, timeout=2.0, check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


def status(db: PathLike, now: Optional[datetime] = None) -> Dict[str, Any]:
    """One dict with everything the status card shows. Never raises on a
    missing or half-written file: it reports ``missing`` / ``unknown``."""
    db = Path(db)
    now = now or datetime.now(timezone.utc)
    out: Dict[str, Any] = {"db": str(db), "status": "missing", "size_mb": None, "last_event": None,
                           "last_event_kind": None, "last_beat": None, "started": None, "coins": 0,
                           "coins_1h": 0, "coins_24h": 0, "grads_24h": 0, "last_snapshot": None,
                           "snapshots": 0, "warnings_24h": 0, "last_warning": None}
    con = _connect(db)
    if con is None:
        return out
    out["size_mb"] = db.stat().st_size / 1e6
    day, hour = (now - timedelta(hours=24)).isoformat(), (now - timedelta(hours=1)).isoformat()
    with closing(con):
        try:
            ev = [dict(r) for r in con.execute(
                "SELECT ts, kind, level, data FROM events ORDER BY id DESC LIMIT 2000")]
            tok = con.execute(
                "SELECT COUNT(*) n, SUM(first_seen_at >= ?) h1, SUM(first_seen_at >= ?) d1, "
                "SUM(graduated_at >= ?) g1 FROM tokens", (hour, day, day)).fetchone()
            snap = con.execute("SELECT id, ts FROM snapshots ORDER BY id DESC LIMIT 1").fetchone()
        except sqlite3.OperationalError:      # tables not created yet
            out["status"] = "unknown"
            return out
    out.update(coins=tok["n"] or 0, coins_1h=tok["h1"] or 0, coins_24h=tok["d1"] or 0, grads_24h=tok["g1"] or 0)
    if snap:
        out.update(snapshots=snap["id"], last_snapshot=_ts(snap["ts"]))
    if not ev:
        out["status"] = "unknown"
        return out
    out["last_event"], out["last_event_kind"] = _ts(ev[0]["ts"]), ev[0]["kind"]
    for e in ev:                                         # newest first
        t = _ts(e["ts"])
        if out["last_beat"] is None and e["kind"] in ALIVE:
            out["last_beat"] = t
        if out["started"] is None and e["kind"] == "collector_started":
            out["started"] = t
        if e["level"] in ("warning", "error") and t and t >= now - timedelta(hours=24):
            out["warnings_24h"] += 1
            if out["last_warning"] is None:
                out["last_warning"] = (t, e["kind"])
    out["status"] = classify(ev[0]["kind"], out["last_event"], out["last_beat"], now)
    return out


def classify(last_kind: str, last_event: Optional[datetime], last_beat: Optional[datetime],
             now: datetime) -> str:
    """running = heartbeat within 150 s; feed_down = the program is up but its
    websocket is reconnecting (a recent disconnect/silence event); stopped =
    it said so, or no sign of life for longer than that (a crash or a
    sleeping PC writes nothing at all)."""
    if last_kind == "collector_stopped":
        return "stopped"
    if last_beat is not None and now - last_beat <= MAX_BEAT_GAP:
        return "running"
    if last_kind in DOWN and last_event is not None and now - last_event <= RETRY_WINDOW:
        return "feed_down"
    return "stopped"
