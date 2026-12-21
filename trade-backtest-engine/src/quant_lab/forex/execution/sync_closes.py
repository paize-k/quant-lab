"""Book trades that OANDA closed while their bot wasn't running.

A bot records an exit when it *sees* the fill: on its normal poll, or on
start-up (``LiveBot.reconcile`` replays the transactions it missed). If a bot
is stopped and stays stopped (for example after its kill switch), a trade
closed at OANDA by its stop, target or the kill switch's close order is never
booked: the bot's file still says "open", and the closed P&L is missing.

``plan`` compares every open order in a state file with OANDA, and ``apply``
books the ones OANDA has closed exactly as the bot would have:

* one exit fill per leg, at OANDA's average close price, carrying OANDA's
  realised P&L + financing and the closing transaction id (the same id the
  bot's own poll would use, so if the bot is started later it recognises the
  fill and does not book it twice);
* once no leg is left open: the bracket becomes ``closed`` and a ``trades``
  row is written (gross = OANDA's realised P&L, the broker's number wins);
* a ``trade_closed`` event with ``synced_from_broker: true``.

Brackets the bot marked ``reconciled_missing`` (closed at the broker, fills
never seen) are booked the same way. Nothing else in the file is touched (the
bot's state flag, breakers and settings stay as they are). Only GET requests
go to OANDA.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from quant_lab.core.live import StateStore
from quant_lab.core.live.types import Fill, FillKind

SYNC_STATUSES = ("open", "closing", "reconciled_missing")
Request = Callable[..., Dict[str, Any]]


def _ts(s: str) -> datetime:
    from quant_lab.forex.execution.oanda import _ts as oanda_ts
    return oanda_ts(s)


def _kind(trade: Dict[str, Any]) -> FillKind:
    if (trade.get("takeProfitOrder") or {}).get("state") == "FILLED":
        return FillKind.TARGET
    for k in ("stopLossOrder", "trailingStopLossOrder", "guaranteedStopLossOrder"):
        if (trade.get(k) or {}).get("state") == "FILLED":
            return FillKind.STOP
    return FillKind.CLOSE


def plan(db: Path, request: Request, bots: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """Every bot order that the file holds as open (or missing) and OANDA has
    closed, with the fills that would book it. Reads only."""
    store = StateStore(db, "_sync")
    try:
        rows = [dict(r) for r in store.db.execute(
            f"SELECT client_id, bot, symbol, side, legs, open_legs, status, fill_price, source FROM brackets "
            f"WHERE status IN ({','.join('?' * len(SYNC_STATUSES))}) ORDER BY created", SYNC_STATUSES)]
    finally:
        store.close()
    out = []
    for b in rows:
        if bots and b["bot"] not in bots:
            continue
        if not str(b["source"] or "oanda").lower().startswith(("oanda", "broker")):
            continue                                    # paper orders have nothing at OANDA
        legs = json.loads(b["legs"])
        open_legs = json.loads(b["open_legs"])
        fills, still_open, unknown = [], [], []
        for i in open_legs:
            try:
                t = request("GET", f"/v3/accounts/{{acct}}/trades/@{b['client_id']}:L{i}").get("trade", {})
            except Exception as e:                      # not found at OANDA, network...
                unknown.append({"leg": i, "error": str(e)[:200]})
                continue
            if t.get("state") != "CLOSED":
                still_open.append(i)
                continue
            units = abs(float(t.get("initialUnits", legs[i][0])))
            closing = (t.get("closingTransactionIDs") or [""])[-1]
            fills.append(Fill(b["client_id"], i, _kind(t), -int(b["side"]), units,
                              float(t["averageClosePrice"]), _ts(t["closeTime"]), 0.0, str(closing),
                              realized_pnl=float(t.get("realizedPL", 0) or 0) + float(t.get("financing", 0) or 0)))
        if fills:
            out.append({"db": Path(db).name, "bot": b["bot"], "client_id": b["client_id"], "symbol": b["symbol"],
                        "side": b["side"], "status": b["status"], "entry": b["fill_price"], "fills": fills,
                        "legs_still_open": still_open, "unknown": unknown,
                        "realized": sum(f.realized_pnl for f in fills)})
        elif unknown:
            out.append({"db": Path(db).name, "bot": b["bot"], "client_id": b["client_id"], "symbol": b["symbol"],
                        "side": b["side"], "status": b["status"], "entry": b["fill_price"], "fills": [],
                        "legs_still_open": still_open, "unknown": unknown, "realized": 0.0})
    return out


def apply(db: Path, items: List[Dict[str, Any]]) -> Optional[Path]:
    """Book ``items`` from ``plan``. Saves ``<db>.<time>.bak`` first and
    returns its path (None if there was nothing to do)."""
    todo = [x for x in items if x["fills"]]
    if not todo:
        return None
    db = Path(db)
    backup = db.with_name(f"{db.name}.{datetime.now():%Y%m%d-%H%M%S-%f}.bak")
    src = StateStore(db, "_sync")
    try:
        src.db.execute("PRAGMA wal_checkpoint(FULL)")
        bk = __import__("sqlite3").connect(str(backup))
        src.db.backup(bk)
        bk.close()
        for item in todo:
            s = src.for_bot(item["bot"])
            with s.db:
                s.db.execute("BEGIN")
                b = s.bracket(item["client_id"])
                if b is None or b["status"] not in SYNC_STATUSES:
                    continue                            # booked already (by the bot or an earlier run)
                open_legs = list(b["open_legs"])
                for f in item["fills"]:
                    if s.has_fill(f):
                        continue
                    s.add_fill(f)
                    s.log_event("fill", **{**f.to_dict(), "synced_from_broker": True})
                    open_legs = [i for i in open_legs if i != f.leg]
                s.update_bracket(item["client_id"], open_legs=open_legs)
                if open_legs:
                    continue
                fills = s.fills(item["client_id"])
                exits = [x for x in fills if x["kind"] != FillKind.ENTRY.value]
                gross = sum(x["realized_pnl"] or 0.0 for x in exits)
                fees = sum(x["fee"] or 0.0 for x in fills)
                last = max(item["fills"], key=lambda f: f.ts)
                avg_exit = sum(x["price"] * x["qty"] for x in exits) / max(sum(x["qty"] for x in exits), 1e-12)
                reason = s.get(f"close_reason:{item['client_id']}") or last.kind.value
                qty = sum(l.qty for l in b["legs"])
                s.update_bracket(item["client_id"], status="closed")
                s.add_trade(client_id=item["client_id"], symbol=b["symbol"], side=b["side"], qty=qty,
                            entry_price=b["fill_price"], exit_price=avg_exit, gross_pnl=gross, fees=fees,
                            net_pnl=gross - fees, exit_reason=reason, closed=last.ts.isoformat(), tag=b["tag"],
                            source=b.get("source"))
                s.log_event("trade_closed", client_id=item["client_id"], net_pnl=gross - fees, reason=reason,
                            symbol=b["symbol"], side=b["side"], qty=qty, entry_price=b["fill_price"],
                            exit_price=avg_exit, risk_money=b.get("risk_money"), synced_from_broker=True)
    finally:
        src.close()
    return backup


def describe(items: List[Dict[str, Any]]) -> List[str]:
    lines = []
    for x in items:
        side = {1: "long", -1: "short"}.get(x["side"], x["side"])
        if x["fills"]:
            when = max(f.ts for f in x["fills"]).strftime("%d %b %H:%M UTC")
            part = f" ({len(x['legs_still_open'])} leg(s) still open)" if x["legs_still_open"] else ""
            lines.append(f"{x['bot']} {side} {x['client_id']}: closed at OANDA {when}, "
                         f"realised {x['realized']:+,.2f}{part} -> will be booked")
        for u in x["unknown"]:
            lines.append(f"{x['bot']} {x['client_id']} leg {u['leg']}: OANDA didn't return it ({u['error']}); "
                         "left alone")
    return lines or ["every open order in this file is still open at OANDA: nothing to do"]
