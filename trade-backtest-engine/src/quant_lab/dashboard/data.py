"""Read-only views of a bot's state file (``forex_state.db``, ``futures_state.db``).

Everything here opens SQLite with ``mode=ro``: the dashboard can look while a
bot is writing (the bot runs SQLite in WAL mode, which lets readers and one
writer work at the same time), but it can never change or lock the bot's
state. Each function opens a fresh connection and closes it, so a refresh
always sees the latest committed rows.

The tables are described in ``quant_lab/core/live/store.py``.

**Where a result came from.** Every order and trade is tagged with a
``source`` (``oanda-practice``, ``paper-synthetic``...). Rows written before
that tag existed are classified from evidence, see ``classify``. The page
shows broker results by default so a paper replay can't distort them, and
``clear_paper_results`` removes old paper rows (after a backup), never broker
ones. That function is the *only* place the dashboard writes.
"""

from __future__ import annotations

import json
import re
import shutil
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Union

import pandas as pd

PathLike = Union[str, Path]

# Events that mean "the bot wanted to trade and something said no".
REJECTION_KINDS = ("order_rejected", "entry_rejected", "entry_blocked", "entry_expired",
                   "stale_bar", "breaker", "breaker_trip", "kill_switch_error",
                   "reconcile_missing_fills", "reconcile_dropped_unsent", "unknown_fill")
PROBLEM_LEVELS = ("warning", "error", "critical")
# Result views offered on the page.
VIEW_BROKER, VIEW_PAPER, VIEW_ALL = "broker", "paper", "all"
_BROKER_PREFIXES = ("oanda", "ib", "rithmic", "broker")
_CID_TS = re.compile(r"-(\d{8}T\d{6})-\d+$")

# Bot states in which a bot is (or was, if it crashed) attached to a broker.
ACTIVE_STATES = ("starting", "reconciling", "flat", "entry_pending", "in_position", "exiting")


def connect_ro(db: PathLike) -> Optional[sqlite3.Connection]:
    """Open ``db`` read-only, or return None if it does not exist yet."""
    p = Path(db)
    if not p.is_file():
        return None
    con = sqlite3.connect(f"{p.resolve().as_uri()}?mode=ro", uri=True, timeout=2.0,
                          check_same_thread=False)
    con.row_factory = sqlite3.Row
    return con


def _rows(db: PathLike, sql: str, args: Iterable[Any] = ()) -> List[Dict[str, Any]]:
    con = connect_ro(db)
    if con is None:
        return []
    with closing(con):
        try:
            return [dict(r) for r in con.execute(sql, tuple(args))]
        except sqlite3.OperationalError:     # table not created yet
            return []


def find_state_dbs(folder: PathLike) -> List[Path]:
    """Bot state files in ``folder``: ``*_state.db`` first, then other ``*.db``."""
    f = Path(folder)
    if not f.is_dir():
        return []
    named = sorted(f.glob("*_state.db"))
    return named + sorted(p for p in f.glob("*.db") if p not in named)


def list_bots(db: PathLike) -> List[str]:
    """Bot names (one per instrument) that have ever recorded a state."""
    return [r["bot"] for r in _rows(db, "SELECT DISTINCT bot FROM kv WHERE key='fsm_state' ORDER BY bot")]


def kv(db: PathLike, bot: str) -> Dict[str, Any]:
    out = {}
    for r in _rows(db, "SELECT key, value FROM kv WHERE bot=?", (bot,)):
        try:
            out[r["key"]] = json.loads(r["value"])
        except (TypeError, ValueError):
            out[r["key"]] = r["value"]
    return out


def _parse_ts(s: Optional[str]) -> Optional[datetime]:
    if not s:
        return None
    try:
        ts = datetime.fromisoformat(str(s))
    except ValueError:
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=timezone.utc)


def last_activity(db: PathLike, bot: str) -> Optional[datetime]:
    """Time of the bot's most recent event (its heartbeat)."""
    r = _rows(db, "SELECT ts FROM events WHERE bot=? ORDER BY id DESC LIMIT 1", (bot,))
    return _parse_ts(r[0]["ts"]) if r else None


# ----------------------------------------------------------------- sources
def source_group(source: Optional[str]) -> str:
    """``broker``, ``paper`` or ``unknown``."""
    s = source.lower() if isinstance(source, str) else ""
    if s.startswith("paper") or s.startswith("replay"):
        return VIEW_PAPER
    if s.startswith(_BROKER_PREFIXES):
        return VIEW_BROKER
    return "unknown"


def _bar_ts_from_client_id(cid: str) -> Optional[datetime]:
    m = _CID_TS.search(cid or "")
    if not m:
        return None
    return datetime.strptime(m.group(1), "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)


def classify(db: PathLike) -> Dict[str, str]:
    """``client_id -> source`` for every bracket.

    Tagged rows use their tag. Untagged (older) rows are judged on evidence:

    1. a fill carrying a broker transaction id (OANDA and IB set one, the
       paper broker never does) -> ``broker-untagged``;
    2. fills without one -> ``paper-untagged``;
    3. no fills, but the bar in the order id is over a day older than the
       time the order was written: only a replay of old or synthetic bars
       does that -> ``replay-untagged``;
    4. otherwise ``unknown``. Unknown rows are shown with broker results (it
       is safer to show too much than to hide a real rejection) and are
       never deleted.
    """
    rows = _rows(db, """
        SELECT b.client_id, b.created, b.source AS tag,
               (SELECT COUNT(*) FROM fills f WHERE f.client_id=b.client_id) AS n_fills,
               (SELECT COUNT(*) FROM fills f WHERE f.client_id=b.client_id
                    AND f.broker_id IS NOT NULL AND f.broker_id != '') AS n_broker
        FROM brackets b""")
    if not rows:   # very old file without the source column
        rows = _rows(db, """
            SELECT b.client_id, b.created, NULL AS tag,
                   (SELECT COUNT(*) FROM fills f WHERE f.client_id=b.client_id) AS n_fills,
                   (SELECT COUNT(*) FROM fills f WHERE f.client_id=b.client_id
                        AND f.broker_id IS NOT NULL AND f.broker_id != '') AS n_broker
            FROM brackets b""")
    out = {}
    for r in rows:
        if r["tag"]:
            out[r["client_id"]] = r["tag"]
        elif r["n_broker"]:
            out[r["client_id"]] = "broker-untagged"
        elif r["n_fills"]:
            out[r["client_id"]] = "paper-untagged"
        else:
            bar_ts, created = _bar_ts_from_client_id(r["client_id"]), _parse_ts(r["created"])
            old_bar = bar_ts and created and abs((created - bar_ts).total_seconds()) > 86_400
            out[r["client_id"]] = "replay-untagged" if old_bar else "unknown"
    return out


def in_view(df: pd.DataFrame, view: str) -> pd.DataFrame:
    """Rows of ``df`` (which has a ``source`` column) that belong to ``view``.
    The broker view also keeps ``unknown`` rows."""
    if view == VIEW_ALL or df.empty or "source" not in df:
        return df
    groups = df["source"].map(source_group)
    keep = groups.isin([VIEW_BROKER, "unknown"]) if view == VIEW_BROKER else groups == VIEW_PAPER
    return df[keep].reset_index(drop=True)


def _with_sources(df: pd.DataFrame, db: PathLike) -> pd.DataFrame:
    if df.empty:
        df["source"] = pd.Series(dtype=object)
        return df
    known = classify(db)
    tagged = df["source"] if "source" in df else pd.Series([None] * len(df), index=df.index)
    df["source"] = [t if isinstance(t, str) and t else known.get(c, "unknown")
                    for t, c in zip(tagged, df["client_id"])]
    return df


# ------------------------------------------------------------------ trades
def trades(db: PathLike, bot: Optional[str] = None) -> pd.DataFrame:
    q, args = "SELECT * FROM trades", []
    if bot:
        q += " WHERE bot=?"
        args.append(bot)
    df = pd.DataFrame(_rows(db, q + " ORDER BY closed", args))
    if df.empty:
        return pd.DataFrame(columns=["bot", "client_id", "symbol", "side", "qty", "entry_price", "exit_price",
                                     "gross_pnl", "fees", "net_pnl", "exit_reason", "closed", "tag", "source"])
    df = _with_sources(df, db)
    df["closed"] = pd.to_datetime(df["closed"], utc=True, format="ISO8601")
    df["side"] = df["side"].map({1: "long", -1: "short"}).fillna(df["side"])
    return df


def equity_curve(trades_df: pd.DataFrame, start: float = 0.0) -> pd.DataFrame:
    """Cumulative net P&L after each closed trade, plus its drawdown.

    Drawdown is measured from the running peak of the curve, so it is in
    money: "how far below my best point am I right now?"."""
    if trades_df.empty:
        return pd.DataFrame(columns=["closed", "equity", "drawdown"])
    eq = start + trades_df["net_pnl"].astype(float).cumsum()
    out = pd.DataFrame({"closed": trades_df["closed"].values, "equity": eq.values})
    out["drawdown"] = out["equity"] - out["equity"].cummax().clip(lower=start)
    return out


def summary(trades_df: pd.DataFrame, day_start: Optional[datetime] = None) -> Dict[str, Any]:
    """Headline numbers: count, net P&L, win rate, profit factor, expectancy."""
    n = len(trades_df)
    if n == 0:
        return {"trades": 0, "net_pnl": 0.0, "today_pnl": 0.0, "win_rate": None,
                "profit_factor": None, "expectancy": None, "fees": 0.0}
    pnl = trades_df["net_pnl"].astype(float)
    wins, losses = pnl[pnl > 0].sum(), -pnl[pnl < 0].sum()
    today = pnl[trades_df["closed"] >= pd.Timestamp(day_start)].sum() if day_start is not None else 0.0
    return {"trades": n, "net_pnl": float(pnl.sum()), "today_pnl": float(today),
            "win_rate": float((pnl > 0).mean()),
            "profit_factor": float(wins / losses) if losses > 0 else None,
            "expectancy": float(pnl.mean()), "fees": float(trades_df["fees"].astype(float).sum())}


# --------------------------------------------------------- orders/positions
def _bracket_frame(rows: List[Dict[str, Any]]) -> pd.DataFrame:
    out = []
    for r in rows:
        legs = json.loads(r["legs"])
        open_legs = json.loads(r["open_legs"])
        out.append({
            "bot": r["bot"], "client_id": r["client_id"], "symbol": r["symbol"],
            "side": {1: "long", -1: "short"}.get(r["side"], r["side"]), "status": r["status"],
            "type": r["order_type"], "entry": r["entry_price"], "fill": r["fill_price"],
            "stop": r["stop"], "targets": ", ".join(f"{t:g}" if t is not None else "none" for _, t in legs),
            "qty": sum(q for q, _ in legs), "open_qty": sum(legs[i][0] for i in open_legs),
            "risk": r["risk_money"], "tag": r["tag"], "created": r["created"], "updated": r["updated"],
            "source": r.get("source"),
        })
    return pd.DataFrame(out)


def open_positions(db: PathLike, bot: Optional[str] = None) -> pd.DataFrame:
    """Brackets the bot believes are live: working entries and open trades."""
    q = "SELECT * FROM brackets WHERE status IN ('pending','open','closing')"
    args: List[Any] = []
    if bot:
        q += " AND bot=?"
        args.append(bot)
    return _with_sources(_bracket_frame(_rows(db, q + " ORDER BY created", args)), db)


def held(opens: pd.DataFrame) -> pd.DataFrame:
    """Rows of ``open_positions`` that are real trades at the broker (filled,
    or filled and being closed), not entries still waiting to fill."""
    if opens.empty:
        return opens
    return opens[opens["status"].isin(["open", "closing"])]


def position_label(opens: pd.DataFrame) -> Dict[str, Any]:
    """What a bot actually holds, read from its orders, for the bot card badge.

    ``{"style", "text", "n"}``: ``Short 9 @ 7319.5``, ``Closing``, ``Entry
    pending`` or ``Flat``. This, not the bot's own state flag, is what the
    card shows, so the card can never say "Flat" next to an open trade."""
    h = held(opens)
    if not h.empty:
        if (h["status"] == "closing").any():
            return {"style": "warning", "text": "Closing", "n": len(h)}
        if len(h) == 1:
            r = h.iloc[0]
            px = "" if pd.isna(r["fill"]) else f" @ {r['fill']:g}"
            return {"style": "primary", "text": f"{str(r['side']).capitalize()} {r['open_qty']:g}{px}", "n": 1}
        return {"style": "primary", "text": f"{len(h)} positions", "n": len(h)}
    if not opens.empty:
        return {"style": "warning", "text": "Entry pending", "n": 0}
    return {"style": "neutral", "text": "Flat", "n": 0}


_HOLDING_STATES = ("in_position", "exiting")


def state_mismatch(state: str, opens: pd.DataFrame) -> Optional[str]:
    """Text of a warning when the bot's own state disagrees with its orders,
    else None. Until 4 Dec 2026 a bot on a shared account could be switched to
    "flat" by another pair's close; a restart re-checks against the broker.
    A stopped bot is not a mismatch: its trade keeps its stop at the broker."""
    h = held(opens)
    if not h.empty and state == "flat":
        return (f"The bot's state says {state.replace('_', ' ')} but a trade is open. It won't manage "
                "this trade (no exit signal) until it is restarted, which re-checks with the broker.")
    if h.empty and state in _HOLDING_STATES:
        return (f"The bot's state says {state.replace('_', ' ')} but no trade is open in the database. "
                "Restart the bot to re-check with the broker.")
    return None


def fills(db: PathLike, bot: str) -> pd.DataFrame:
    """Executions of ``bot``'s own orders (entries, stops, targets, closes),
    oldest first, with the order's side. Used for the price chart markers."""
    rows = _rows(db, """
        SELECT f.id, f.client_id, f.leg, f.kind, f.qty, f.price, f.ts, f.broker_id, b.side AS order_side
        FROM fills f JOIN brackets b ON b.client_id=f.client_id
        WHERE b.bot=? ORDER BY f.id""", (bot,))
    cols = ["client_id", "leg", "kind", "qty", "price", "ts", "broker_id", "order_side"]
    df = pd.DataFrame(rows, columns=["id", *cols])
    if df.empty:
        return df[cols]
    # Copies of one broker execution (written by the shared-account bug) count once.
    has_id = df["broker_id"].fillna("") != ""
    df = pd.concat([df[has_id].drop_duplicates(["client_id", "broker_id", "kind", "leg"]), df[~has_id]])
    df = df.sort_values("id")
    df["ts"] = pd.to_datetime(df["ts"], utc=True, format="ISO8601")
    return df[cols].reset_index(drop=True)


def orders(db: PathLike, bot: Optional[str] = None, limit: int = 200) -> pd.DataFrame:
    """Every bracket the bot sent, newest first, whatever happened to it."""
    q, args = "SELECT * FROM brackets", []
    if bot:
        q += " WHERE bot=?"
        args.append(bot)
    return _with_sources(_bracket_frame(_rows(db, q + " ORDER BY created DESC LIMIT ?", [*args, limit])), db)


# ------------------------------------------------------------------ events
def events(db: PathLike, bot: Optional[str] = None, kinds: Optional[Iterable[str]] = None,
           levels: Optional[Iterable[str]] = None, limit: int = 500) -> pd.DataFrame:
    """The bot's event log, newest first, with the JSON payload kept as a dict
    in ``data`` and flattened to readable text in ``details``."""
    q, args = "SELECT * FROM events WHERE 1=1", []
    if bot:
        q += " AND bot=?"
        args.append(bot)
    for col, vals in (("kind", kinds), ("level", levels)):
        vals = list(vals or [])
        if vals:
            q += f" AND {col} IN ({','.join('?' * len(vals))})"
            args += vals
    rows = _rows(db, q + " ORDER BY id DESC LIMIT ?", [*args, limit])
    for r in rows:
        try:
            r["data"] = json.loads(r["data"])
        except (TypeError, ValueError):
            r["data"] = {"raw": r["data"]}
        r["details"] = ", ".join(f"{k}={v}" for k, v in r["data"].items())
    df = pd.DataFrame(rows, columns=["id", "bot", "ts", "level", "kind", "data", "details"])
    if not df.empty:
        df["ts"] = pd.to_datetime(df["ts"], utc=True, format="ISO8601")
    return df


def problems(db: PathLike, bot: Optional[str] = None, limit: int = 200) -> pd.DataFrame:
    """Rejections, blocks, breaker trips, and anything logged at warning or above."""
    a = events(db, bot, kinds=REJECTION_KINDS, limit=limit)
    b = events(db, bot, levels=PROBLEM_LEVELS, limit=limit)
    df = pd.concat([x for x in (a, b) if not x.empty]) if not (a.empty and b.empty) else a
    if df.empty:
        return df
    return df.drop_duplicates("id").sort_values("id", ascending=False).head(limit)


def bars(db: PathLike, bot: str, limit: int = 300) -> pd.DataFrame:
    """Per-bar log lines (``bar`` events, written by live runs): close, the
    strategy's signal, the bot state, and whether entries were blocked."""
    ev = events(db, bot, kinds=["bar"], limit=limit)
    if ev.empty:
        return pd.DataFrame(columns=["bar_ts", "close", "signal", "state", "regime", "entries_blocked"])
    d = pd.DataFrame(list(ev["data"]))
    d["bar_ts"] = pd.to_datetime(d.pop("ts"), utc=True, format="ISO8601") if "ts" in d else ev["ts"].values
    cols = ["bar_ts", "close", "signal", "state", "regime", "entries_blocked"]
    for c in cols:
        if c not in d:
            d[c] = None
    return d[cols].sort_values("bar_ts").reset_index(drop=True)


def signals(db: PathLike, bot: str, limit: int = 100) -> pd.DataFrame:
    """Bars where the strategy did something other than hold."""
    b = bars(db, bot, limit=5000)
    return b[b["signal"].fillna("hold") != "hold"].tail(limit).iloc[::-1].reset_index(drop=True)


# ---------------------------------------------------------- paper account
def paper_accounts(folder: PathLike, db: PathLike) -> Dict[str, Dict[str, Any]]:
    """Paper-on-live-prices accounts (``<db stem>_<SYMBOL>_paper.json``):
    the simulated balance and last price per symbol."""
    stem = Path(db).stem
    out = {}
    for p in sorted(Path(folder).glob(f"{stem}_*_paper.json")):
        try:
            data = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        sym = p.name[len(stem) + 1:-len("_paper.json")]
        last = data.get("last", {}).get(sym, {})
        out[sym] = {"balance": data.get("balance"), "last_close": last.get("close"),
                    "last_bar": last.get("ts"), "file": p.name}
    return out


# ----------------------------------------------------------------- reports
def list_reports(folder: PathLike) -> List[Path]:
    """HTML backtest reports in ``folder/reports``, newest first."""
    r = Path(folder) / "reports"
    if not r.is_dir():
        return []
    return sorted(r.glob("*.html"), key=lambda p: p.stat().st_mtime, reverse=True)


# ----------------------------------------------------------- cleaning up
def paper_results(db: PathLike, bot: Optional[str] = None) -> List[str]:
    """Client ids of *finished* paper/replay orders: the rows
    ``clear_paper_results`` would delete. Open ones and broker or unknown
    ones are never included."""
    src = classify(db)
    q, args = "SELECT client_id FROM brackets WHERE status NOT IN ('pending','open','closing')", []
    if bot:
        q += " AND bot=?"
        args.append(bot)
    return [r["client_id"] for r in _rows(db, q, args) if source_group(src.get(r["client_id"])) == VIEW_PAPER]


def clear_paper_results(db: PathLike, bot: Optional[str] = None,
                        backup_dir: Optional[PathLike] = None) -> Dict[str, Any]:
    """Delete finished paper/synthetic orders, their fills, trades and events.

    A full copy of the file is saved first (``<name>.<time>.bak`` next to it,
    restorable by renaming it back), then everything is deleted in one
    transaction, so it either all happens or none of it does. Broker rows and
    rows of unknown origin are never touched, nor is the bot's own state
    (``kv``). Safe while a bot is running: SQLite serialises the write, and
    the bot never looks at finished orders again."""
    path = Path(db)
    ids = paper_results(path, bot)
    if not ids:
        return {"orders": 0, "trades": 0, "fills": 0, "events": 0, "backup": None}
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = Path(backup_dir or path.parent) / f"{path.name}.{stamp}.bak"
    src = sqlite3.connect(str(path), timeout=10)
    try:
        with closing(sqlite3.connect(str(backup))) as dst:
            src.backup(dst)                            # consistent copy, even with WAL
        counts = {}
        src.execute("BEGIN IMMEDIATE")
        try:
            src.execute("CREATE TEMP TABLE gone(client_id TEXT PRIMARY KEY)")
            src.executemany("INSERT INTO gone VALUES(?)", [(i,) for i in ids])
            counts["events"] = src.execute(
                "DELETE FROM events WHERE json_extract(data, '$.client_id') IN (SELECT client_id FROM gone)"
            ).rowcount
            counts["fills"] = src.execute("DELETE FROM fills WHERE client_id IN (SELECT client_id FROM gone)").rowcount
            counts["trades"] = src.execute("DELETE FROM trades WHERE client_id IN (SELECT client_id FROM gone)").rowcount
            counts["orders"] = src.execute(
                "DELETE FROM brackets WHERE client_id IN (SELECT client_id FROM gone)").rowcount
            src.execute("COMMIT")
        except Exception:
            src.execute("ROLLBACK")
            raise
    finally:
        src.close()
    counts["backup"] = str(backup)
    return counts


# ----------------------------------------------------------- blocked entries
def blocked_entries(db: PathLike, bot: Optional[str] = None, limit: int = 2000) -> pd.DataFrame:
    """Signals the bot did *not* act on, and why.

    Any event whose kind contains ``block`` counts (``entry_blocked`` today;
    the Donchian macro bot writes ``macro_block`` with ``filter`` and
    ``reason``). ``family`` groups them: the ``filter`` name when there is
    one, otherwise the text of ``reason`` before the first ``:``, so
    ``"macro: high-impact news"`` and ``"macro: COT extreme"`` both count
    under ``macro``."""
    con = connect_ro(db)
    if con is None:
        return pd.DataFrame(columns=["ts", "kind", "reason", "family", "signal", "tag"])
    with closing(con):
        q, args = "SELECT * FROM events WHERE kind LIKE '%block%'", []
        if bot:
            q += " AND bot=?"
            args.append(bot)
        try:
            rows = [dict(r) for r in con.execute(q + " ORDER BY id DESC LIMIT ?", (*args, limit))]
        except sqlite3.OperationalError:
            rows = []
    out = []
    for r in rows:
        try:
            d = json.loads(r["data"])
        except (TypeError, ValueError):
            d = {}
        reason = str(d.get("reason") or d.get("filter") or "unspecified")
        family = d.get("filter") or (reason.split(":", 1)[0].strip() if ":" in reason else reason)
        out.append({"ts": r["ts"], "kind": r["kind"], "reason": reason, "family": str(family),
                    "signal": d.get("signal") or d.get("side"), "tag": d.get("tag")})
    df = pd.DataFrame(out, columns=["ts", "kind", "reason", "family", "signal", "tag"])
    if not df.empty:
        df["ts"] = pd.to_datetime(df["ts"], utc=True, format="ISO8601")
    return df
