"""Clean up a state file written while bots on one broker account read each
other's fills (fixed 4 Dec 2026, see ``LiveBot._apply_fill``).

What the bug left behind, and what ``repair`` does about it:

* **copies of one broker execution** in ``fills`` (one per bot on the
  account): keep the first, delete the rest;
* **closed trades with multiplied P&L** (the copies were summed): recompute
  gross from the broker's own realised P&L of the remaining exit fills, and
  put the trade back under the bot that owns the order;
* **``fill`` / ``trade_closed`` events logged under the wrong bot**: delete
  them (the owning bot logged its own copy);
* **a bot whose state says flat while its trade is open**: not edited here.
  Restarting the bot re-checks with the broker and fixes it; ``repair`` lists
  them so you know which to restart.

A full backup is saved first. Nothing happens without ``apply=True``.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Union

PathLike = Union[str, Path]


def _plan(con: sqlite3.Connection) -> Dict[str, Any]:
    dup = [r[0] for r in con.execute("""
        SELECT f.id FROM fills f
        WHERE f.broker_id IS NOT NULL AND f.broker_id != ''
          AND f.id > (SELECT MIN(g.id) FROM fills g WHERE g.client_id=f.client_id AND g.broker_id=f.broker_id
                      AND g.kind=f.kind AND g.leg IS f.leg)""")]
    stray = [r[0] for r in con.execute("""
        SELECT e.id FROM events e JOIN brackets b ON b.client_id=json_extract(e.data, '$.client_id')
        WHERE e.kind IN ('fill', 'trade_closed') AND e.bot != b.bot""")]
    trades = []
    for t in con.execute("SELECT t.client_id, t.bot, t.gross_pnl, t.fees, t.net_pnl, b.bot "
                         "FROM trades t JOIN brackets b ON b.client_id=t.client_id"):
        cid, bot, gross, fees, net, owner = t
        fl = [r for r in con.execute("SELECT id, kind, fee, realized_pnl FROM fills WHERE client_id=?", (cid,))
              if r[0] not in dup]
        exits = [r for r in fl if r[1] != "entry"]
        new_gross = gross
        if exits and all(r[3] is not None for r in exits):
            new_gross = sum(r[3] for r in exits)
        new_fees = sum(r[2] for r in fl)
        new_net = new_gross - new_fees
        if owner != bot or abs(new_net - net) > 1e-6:
            trades.append({"client_id": cid, "bot": owner, "was_bot": bot, "gross_pnl": new_gross,
                           "fees": new_fees, "net_pnl": new_net, "was_net_pnl": net})
    out_of_sync = []
    for bot, state in con.execute("SELECT bot, value FROM kv WHERE key='fsm_state'"):
        state = json.loads(state)
        n = con.execute("SELECT COUNT(*) FROM brackets WHERE bot=? AND status IN ('open','closing')",
                        (bot,)).fetchone()[0]
        if (n and state == "flat") or (not n and state in ("in_position", "exiting")):
            out_of_sync.append({"bot": bot, "state": state, "open_trades": n})
    return {"duplicate_fills": dup, "stray_events": stray, "trades": trades, "out_of_sync": out_of_sync}


def repair(db: PathLike, apply: bool = False) -> Dict[str, Any]:
    """Report (and with ``apply=True`` fix) what the shared-account bug left
    in ``db``. Returns the plan, plus ``backup`` when it wrote anything."""
    path = Path(db)
    # a look opens read-only, so it can't touch a file a running bot is writing
    con = (sqlite3.connect(str(path), timeout=10) if apply
           else sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=10))
    try:
        try:
            plan = _plan(con)
        except sqlite3.OperationalError:          # not a bot state file (no such table)
            plan = {"duplicate_fills": [], "stray_events": [], "trades": [], "out_of_sync": []}
        plan["backup"] = None
        if not apply or not (plan["duplicate_fills"] or plan["stray_events"] or plan["trades"]):
            return plan
        backup = path.with_name(f"{path.name}.{datetime.now().strftime('%Y%m%d-%H%M%S')}.bak")
        with closing(sqlite3.connect(str(backup))) as dst:
            con.backup(dst)
        con.execute("BEGIN IMMEDIATE")
        try:
            con.executemany("DELETE FROM fills WHERE id=?", [(i,) for i in plan["duplicate_fills"]])
            con.executemany("DELETE FROM events WHERE id=?", [(i,) for i in plan["stray_events"]])
            con.executemany("UPDATE trades SET bot=?, gross_pnl=?, fees=?, net_pnl=? WHERE client_id=?",
                            [(t["bot"], t["gross_pnl"], t["fees"], t["net_pnl"], t["client_id"])
                             for t in plan["trades"]])
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise
        plan["backup"] = str(backup)
        return plan
    finally:
        con.close()


def describe(plan: Dict[str, Any]) -> List[str]:
    """Plain-English lines for the script's output."""
    lines = [f"{len(plan['duplicate_fills'])} duplicate fill rows",
             f"{len(plan['stray_events'])} fill/trade events logged under the wrong bot"]
    for t in plan["trades"]:
        who = f" (moved from {t['was_bot']})" if t["was_bot"] != t["bot"] else ""
        lines.append(f"trade {t['client_id']}: net P&L {t['was_net_pnl']:+.2f} -> {t['net_pnl']:+.2f}{who}")
    for b in plan["out_of_sync"]:
        lines.append(f"{b['bot']}: state '{b['state']}' but {b['open_trades']} open trade(s) -> restart this bot")
    return lines
