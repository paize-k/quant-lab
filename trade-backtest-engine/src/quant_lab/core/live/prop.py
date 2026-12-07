"""Prop-account copy desk: turn each bot trade into an order you can place by
hand on a small prop account (Alpha Capital "Alpha Direct" by default), and
keep a running tally of how much of the account's loss limits is used.

The paper bots size their trades for a 100k OANDA practice account. A copy
trader needs something else: *how many lots on my $2,500 account*, and
*does this trade fit the prop firm's rules*. ``PropDesk`` answers that for
every alert ``TelegramNotifier`` sends:

* **lot size** for about ``target_risk`` (default $17.50) lost at the stop,
  rounded *down* to the lot step, and a **SKIP** flag when even the minimum
  lot would lose more than the per-asset limit ($25), or when the daily,
  per-asset or open-lots room is used up;
* **news windows**: a warning when an entry is due inside the
  ``news_minutes`` (5) window around a high-impact release, and a heads-up
  before a release while a copy is open (its stop or target filling inside
  the window breaks the rule too);
* **Friday close**: reminders on Friday afternoon (New York time) to close
  every copy before the weekend, and a flag on new Friday trades;
* **tally**: the room left under the daily loss ($75), per-asset loss ($25),
  trailing drawdown ($125) and max open lots (1.25), from the copies the
  alerts suggested.

The tally lives in a small SQLite file (``prop_ledger.db`` by default) that
every bot process shares, because the daily loss limit covers the whole
account, whichever bot a trade came from. It only knows what the alerts
suggested: if you skip a trade, change a size or close early, tell it with
``python prop_ledger.py`` (``skip``, ``lots``, ``close``), or the numbers
drift from MT5. MT5 is always the truth.

Money assumptions: the OANDA account the bot trades and the prop account
are both in USD. ``risk_money / qty`` (from the bot's own event) is then the
dollars lost per unit at the stop, which already includes the JPY or CHF
conversion. One prop lot is ``contract_size`` units: 100,000 for FX pairs,
100 ounces for gold (XAU_USD, the usual MT5 XAUUSD contract), and for index CFDs whatever the prop firm's MT5 symbol specification says
(set ``PROP_CONTRACT_SIZES``; the default of 1 is a guess to check).

None of the bots has a proven edge. These alerts make copies fit the rules;
they do not make the trades good.

Settings come from ``.env`` (all optional except ``PROP_BALANCE``, which
turns the desk on); money limits may be dollars or a percent of the balance::

    PROP_NAME=Alpha Direct
    PROP_BALANCE=2500
    PROP_TARGET_RISK=17.5        # aimed-at loss at the stop, per trade
    PROP_MAX_ASSET_LOSS=1%       # open loss allowed on one instrument
    PROP_DAILY_LOSS=3%
    PROP_MAX_DRAWDOWN=5%         # trailing
    PROP_MAX_LOTS=1.25
"""

from __future__ import annotations

import math
import sqlite3
import sys
import threading
import time as _time
from dataclasses import dataclass, field
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

NEW_YORK = ZoneInfo("America/New_York")
UTC = timezone.utc
NOT_CCY = {"XAU", "XAG", "XPT", "XPD", "BCO", "WTICO"}   # metals/oil: only the quote currency moves them
# Usual MT5 contract sizes (ounces per 1.00 lot). Without this gold fell through to
# the FX default of 100,000 units and every gold copy was flagged SKIP.
METAL_CONTRACTS = {"XAU_USD": 100.0, "XAG_USD": 5_000.0}


def _hhmm(s: str) -> time:
    h, m = str(s).strip().split(":")
    return time(int(h), int(m))


def _money(raw: Optional[str], balance: float, default: float) -> float:
    """'25', '25.0' or '1%' (of balance)."""
    s = (raw or "").strip().replace(",", "").replace("$", "")
    if not s:
        return default
    if s.endswith("%"):
        return balance * float(s[:-1]) / 100.0
    return float(s)


def _pairs(raw: Optional[str]) -> Dict[str, str]:
    """'NAS100_USD=1, SPX500_USD=10' -> {'NAS100_USD': '1', ...}"""
    out = {}
    for part in (raw or "").split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip().upper()] = v.strip()
    return out


def is_index(symbol: str) -> bool:
    return any(ch.isdigit() for ch in symbol or "")


@dataclass
class PropRules:
    """One prop account's limits. Defaults: Alpha Capital Alpha Direct, $2,500."""
    name: str = "Alpha Direct"
    balance: float = 2_500.0
    target_risk: float = 17.5           # aimed-at loss at the stop, per trade
    max_asset_loss: float = 25.0        # open loss on one instrument (1%)
    daily_loss: float = 75.0            # 3%, from the start-of-day balance/equity
    max_drawdown: float = 125.0         # 5% trailing
    max_lots: float = 1.25              # total open
    min_lot: float = 0.01
    lot_step: float = 0.01
    risk_buffer: float = 1.10           # +10% on the stop loss for spread and slippage
    news_minutes: int = 5               # no open/close this long before and after a release
    news_warn_minutes: int = 20         # heads-up this long before a window, if a copy is open
    same_asset_minutes: int = 10        # a losing close + same-direction re-entry within this adds up
    min_duration_minutes: float = 2.0   # average trade duration must stay above this
    day_start_ny: time = time(17, 0)    # MT5 server midnight (GMT+2/+3) = 17:00 New York
    friday_alerts_ny: Tuple[time, ...] = (time(14, 0), time(16, 0))
    friday_cutoff_ny: time = time(12, 0)  # new trades after this on a Friday get a weekend flag
    contract_sizes: Dict[str, float] = field(default_factory=dict)  # symbol -> units per lot
    symbols: Dict[str, str] = field(default_factory=dict)            # OANDA symbol -> MT5 name

    @classmethod
    def from_env(cls, env: Mapping[str, str]) -> Optional["PropRules"]:
        """Rules from PROP_* settings, or None when PROP_BALANCE is not set."""
        g = lambda k: (env.get(k) or "").strip()          # noqa: E731
        if not g("PROP_BALANCE"):
            return None
        bal = _money(g("PROP_BALANCE"), 0.0, 0.0)
        if bal <= 0:
            raise ValueError("PROP_BALANCE must be a positive number")
        d = cls()
        r = cls(
            name=g("PROP_NAME") or d.name, balance=bal,
            target_risk=_money(g("PROP_TARGET_RISK"), bal, bal * 0.007),
            max_asset_loss=_money(g("PROP_MAX_ASSET_LOSS"), bal, bal * 0.01),
            daily_loss=_money(g("PROP_DAILY_LOSS"), bal, bal * 0.03),
            max_drawdown=_money(g("PROP_MAX_DRAWDOWN"), bal, bal * 0.05),
            max_lots=float(g("PROP_MAX_LOTS") or d.max_lots),
            min_lot=float(g("PROP_MIN_LOT") or d.min_lot),
            lot_step=float(g("PROP_LOT_STEP") or d.lot_step),
            risk_buffer=1.0 + float(g("PROP_RISK_BUFFER_PCT") or 10) / 100.0,
            news_minutes=int(g("PROP_NEWS_MINUTES") or d.news_minutes),
            news_warn_minutes=int(g("PROP_NEWS_WARN_MINUTES") or d.news_warn_minutes),
            day_start_ny=_hhmm(g("PROP_DAY_START_NY") or "17:00"),
            friday_alerts_ny=tuple(_hhmm(x) for x in (g("PROP_FRIDAY_ALERTS_NY") or "14:00,16:00").split(",")
                                   if x.strip()),
            friday_cutoff_ny=_hhmm(g("PROP_FRIDAY_CUTOFF_NY") or "12:00"),
            contract_sizes={k: float(v) for k, v in _pairs(g("PROP_CONTRACT_SIZES")).items()},
            symbols=_pairs(g("PROP_SYMBOLS")),
        )
        if r.target_risk > r.max_asset_loss:
            raise ValueError("PROP_TARGET_RISK is above PROP_MAX_ASSET_LOSS")
        return r

    def contract_size(self, symbol: str) -> float:
        if symbol in self.contract_sizes:
            return self.contract_sizes[symbol]
        if symbol in METAL_CONTRACTS:
            return METAL_CONTRACTS[symbol]
        return 1.0 if is_index(symbol) else 100_000.0

    def mt5_symbol(self, symbol: str) -> str:
        if symbol in self.symbols:
            return self.symbols[symbol]
        return symbol if is_index(symbol) else symbol.replace("_", "")

    def trading_day_start(self, now: datetime) -> datetime:
        """Start (UTC) of the prop firm's trading day that contains ``now``."""
        ny = now.astimezone(NEW_YORK)
        start = datetime.combine(ny.date(), self.day_start_ny, tzinfo=NEW_YORK)
        if ny < start:
            start = datetime.combine(ny.date() - timedelta(days=1), self.day_start_ny, tzinfo=NEW_YORK)
        return start.astimezone(UTC)


# --------------------------------------------------------------------- sizing
@dataclass
class Sizing:
    lots: float                 # 0 when skipped
    risk: float                 # $ lost at the stop at ``lots`` (with the buffer)
    per_lot: float              # $ lost at the stop per 1.00 lot (with the buffer)
    skip: bool
    reason: str = ""            # why skipped
    notes: List[str] = field(default_factory=list)


def size_copy(rules: PropRules, symbol: str, units: float, risk_money: float, *,
              asset_room: float, daily_room: float, open_lots: float) -> Sizing:
    """Lots for one copy. ``units``/``risk_money``: the bot's own size and its
    loss at the stop. Rooms are what is left of each limit right now."""
    if not units or not risk_money or units <= 0 or risk_money <= 0:
        return Sizing(0.0, 0.0, 0.0, True, "the bot sent no size or stop to scale from")
    per_lot = risk_money / units * rules.contract_size(symbol) * rules.risk_buffer
    min_risk = per_lot * rules.min_lot
    if min_risk > rules.max_asset_loss:
        return Sizing(0.0, min_risk, per_lot, True,
                      f"stop too wide: even {rules.min_lot:.2f} lots loses ${min_risk:,.2f} at the stop, "
                      f"over the ${rules.max_asset_loss:,.0f} per-asset limit")
    lots_room = rules.max_lots - open_lots
    limits = [("per-asset room", asset_room), ("daily loss room", daily_room)]
    for what, room in limits:
        if min_risk > room:
            return Sizing(0.0, min_risk, per_lot, True,
                          f"{rules.min_lot:.2f} lots risks ${min_risk:,.2f}, more than the "
                          f"${max(room, 0):,.2f} {what} left")
    if lots_room < rules.min_lot - 1e-9:
        return Sizing(0.0, 0.0, per_lot, True, f"{open_lots:.2f} lots already open (max {rules.max_lots:.2f})")
    cap = min(rules.target_risk, asset_room, daily_room)
    lots = _floor(cap / per_lot, rules.lot_step)
    notes: List[str] = []
    if lots < rules.min_lot:
        lots = rules.min_lot
        notes.append(f"minimum lot risks ${min_risk:,.2f}, above the ${rules.target_risk:,.2f} target "
                     f"but inside the limits")
    if lots > lots_room:
        lots = _floor(lots_room, rules.lot_step)
        notes.append(f"cut to {lots:.2f} lots by the {rules.max_lots:.2f}-lot open limit")
    return Sizing(lots, lots * per_lot, per_lot, False, "", notes)


def _floor(x: float, step: float) -> float:
    return round(math.floor(x / step + 1e-9) * step, 8)


# --------------------------------------------------------------------- ledger
class PropLedger:
    """The copies the alerts suggested, shared by every bot process."""

    COLS = ("client_id", "source", "symbol", "side", "lots", "entry", "stop", "money_per_price",
            "status", "opened", "closed", "pnl", "created")

    def __init__(self, path: Path):
        self.path = str(path)
        with self._db() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS copies (
                client_id TEXT PRIMARY KEY, source TEXT, symbol TEXT, side INTEGER, lots REAL,
                entry REAL, stop REAL, money_per_price REAL, status TEXT, opened TEXT, closed TEXT,
                pnl REAL, created TEXT)""")

    def _db(self) -> sqlite3.Connection:
        c = sqlite3.connect(self.path, timeout=10)
        c.row_factory = sqlite3.Row
        return c

    def _q(self, sql: str, args: Sequence[Any] = ()) -> List[Dict[str, Any]]:
        with self._db() as c:
            return [dict(r) for r in c.execute(sql, args)]

    def add(self, client_id: str, source: str, symbol: str, side: int, lots: float, entry: float,
            stop: float, money_per_price: float, status: str, now: datetime) -> None:
        with self._db() as c:
            c.execute("INSERT OR REPLACE INTO copies (client_id, source, symbol, side, lots, entry, stop, "
                      "money_per_price, status, created) VALUES (?,?,?,?,?,?,?,?,?,?)",
                      (client_id, source, symbol, side, lots, entry, stop, money_per_price, status,
                       now.isoformat()))

    def get(self, client_id: str) -> Optional[Dict[str, Any]]:
        rows = self._q("SELECT * FROM copies WHERE client_id = ?", (client_id,))
        return rows[0] if rows else None

    def find(self, prefix: str) -> List[Dict[str, Any]]:
        return self._q("SELECT * FROM copies WHERE client_id LIKE ? ORDER BY created", (prefix + "%",))

    def update(self, client_id: str, **kv: Any) -> None:
        if not kv:
            return
        bad = set(kv) - set(self.COLS)
        if bad:
            raise ValueError(f"unknown columns {bad}")
        sets = ", ".join(f"{k} = ?" for k in kv)
        with self._db() as c:
            c.execute(f"UPDATE copies SET {sets} WHERE client_id = ?", (*kv.values(), client_id))

    def live(self, source: Optional[str] = None, symbol: Optional[str] = None) -> List[Dict[str, Any]]:
        """Pending and open copies (both count against the limits)."""
        sql, args = "SELECT * FROM copies WHERE status IN ('pending', 'open')", []
        if source is not None:
            sql, args = sql + " AND source = ?", args + [source]
        if symbol is not None:
            sql, args = sql + " AND symbol = ?", args + [symbol]
        return self._q(sql + " ORDER BY created", args)

    def closed_since(self, since: datetime) -> List[Dict[str, Any]]:
        return self._q("SELECT * FROM copies WHERE status = 'closed' AND closed >= ? ORDER BY closed",
                       (since.isoformat(),))

    def all_closed(self) -> List[Dict[str, Any]]:
        return self._q("SELECT * FROM copies WHERE status = 'closed' ORDER BY closed")


def open_risk(row: Mapping[str, Any]) -> float:
    """$ still at risk on one copy: distance to its stop (0 once the stop is past entry)."""
    if row["lots"] <= 0 or row["entry"] is None or row["stop"] is None:
        return 0.0
    return max(0.0, (row["entry"] - row["stop"]) * row["side"]) * row["money_per_price"] * row["lots"]


@dataclass
class Tally:
    daily_room: float
    asset_room: float
    dd_room: float
    open_lots: float
    realized_today: float
    open_risk: float
    recent_loss: float = 0.0


# --------------------------------------------------------------------- news
@dataclass(frozen=True, order=True)
class NewsEvent:
    ts: datetime          # UTC
    currency: str
    name: str


def read_news_csv(path: Path) -> List[NewsEvent]:
    """High-impact rows of a ``ts_utc,currency,name,impact`` CSV: the format
    ``fetch_macro_data.py`` writes to data/macro/calendar.csv. (Read here
    rather than through forex.macro, because core must not import an engine.)"""
    import csv
    out = []
    with Path(path).open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if (row.get("impact") or "high").strip().lower() != "high":
                continue
            ts = datetime.fromisoformat(row["ts_utc"].strip().replace("Z", "+00:00"))
            ts = ts.replace(tzinfo=UTC) if ts.tzinfo is None else ts.astimezone(UTC)
            out.append(NewsEvent(ts, row["currency"].strip().upper(), row["name"].strip()))
    return out


class NewsBook:
    """High-impact releases from the macro calendar CSV(s), re-read when changed."""

    def __init__(self, paths: Iterable[Path]):
        self.paths = [Path(p) for p in paths]
        self._mtimes: Dict[str, float] = {}
        self._cal = None
        self._checked = -1e18

    def calendar(self):
        now = _time.monotonic()
        if self._cal is not None and now - self._checked < 300:
            return self._cal
        self._checked = now
        mt = {str(p): p.stat().st_mtime for p in self.paths if p.exists()}
        if self._cal is None or mt != self._mtimes:
            events: List[NewsEvent] = []
            for p in self.paths:
                if p.exists():
                    try:
                        events += read_news_csv(p)
                    except Exception as e:  # noqa: BLE001 - a bad file must not stop alerts
                        print(f"prop desk: could not read {p}: {e}", file=sys.stderr)
            self._cal, self._mtimes = sorted(set(events)), mt
        return self._cal

    @property
    def available(self) -> bool:
        return any(p.exists() for p in self.paths)

    def between(self, symbol: str, start: datetime, end: datetime):
        """Events affecting ``symbol`` scheduled in [start, end]."""
        ccys = currencies(symbol)
        return [e for e in self.calendar() if e.currency in ccys and start <= e.ts <= end]


def currencies(symbol: str) -> List[str]:
    """Currencies whose news moves an instrument: both legs of an FX pair, the
    quote currency of an index or metal (NAS100_USD -> USD, XAU_USD -> USD)."""
    parts = (symbol or "").upper().split("_")
    return [p for p in parts if len(p) == 3 and p.isalpha() and p not in NOT_CCY]


def _t(ts: datetime) -> str:
    """'13:25 UTC (MT5 15:25)': MT5 server time is New York + 7 hours."""
    mt5 = ts.astimezone(NEW_YORK) + timedelta(hours=7)
    return f"{ts.astimezone(UTC):%H:%M} UTC (MT5 {mt5:%H:%M})"


# --------------------------------------------------------------------- desk
class PropDesk:
    """Adds prop-account lines to the Telegram alerts and sends timed reminders."""

    def __init__(self, rules: PropRules, ledger: PropLedger, source: str, news: Optional[NewsBook] = None,
                 clock: Callable[[], datetime] = lambda: datetime.now(UTC)):
        self.rules, self.ledger, self.source, self.news, self.clock = rules, ledger, source, news, clock
        self._sent: set = set()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()

    @classmethod
    def from_env(cls, env: Mapping[str, str], source: str, root: Path,
                 macro_dir: Optional[Path] = None, **kw: Any) -> Optional["PropDesk"]:
        rules = PropRules.from_env(env)
        if rules is None:
            return None
        ledger = PropLedger(Path((env.get("PROP_LEDGER") or "").strip() or root / "prop_ledger.db"))
        paths = [Path(macro_dir or root / "data" / "macro") / "calendar.csv"]
        extra = (env.get("PROP_NEWS_CSV") or "").strip()
        if extra:
            paths.append(Path(extra))
        return cls(rules, ledger, source, NewsBook(paths), **kw)

    # ------------------------------------------------------------ tally
    def tally(self, symbol: Optional[str] = None, side: Optional[int] = None) -> Tally:
        r, now = self.rules, self.clock()
        live = self.ledger.live()
        risk_all = sum(open_risk(x) for x in live)
        realized = sum(x["pnl"] or 0.0 for x in self.ledger.closed_since(self.rules.trading_day_start(now)))
        recent = 0.0
        asset_risk = 0.0
        if symbol is not None:
            asset_risk = sum(open_risk(x) for x in live if x["symbol"] == symbol)
            since = now - timedelta(minutes=r.same_asset_minutes)
            recent = -sum(min(0.0, x["pnl"] or 0.0) for x in self.ledger.closed_since(since)
                          if x["symbol"] == symbol and x["side"] == side)
        # trailing drawdown, estimated from the copies' realized P&L
        bal = peak = r.balance
        for x in self.ledger.all_closed():
            bal += x["pnl"] or 0.0
            peak = max(peak, bal)
        return Tally(daily_room=r.daily_loss + realized - risk_all,
                     asset_room=r.max_asset_loss - asset_risk - recent,
                     dd_room=r.max_drawdown - (peak - bal) - risk_all,
                     open_lots=sum(x["lots"] for x in live), realized_today=realized,
                     open_risk=risk_all, recent_loss=recent)

    def tally_line(self, t: Optional[Tally] = None) -> str:
        t = t or self.tally()
        r = self.rules
        return (f"Room left: daily ${max(t.daily_room, 0):,.2f} of ${r.daily_loss:,.0f}"
                f" | drawdown ${max(t.dd_room, 0):,.2f} of ${r.max_drawdown:,.0f}"
                f" | lots {max(r.max_lots - t.open_lots, 0):.2f} of {r.max_lots:.2f}"
                f" (today's P&L {t.realized_today:+,.2f}, open risk ${t.open_risk:,.2f})")

    # ------------------------------------------------------------ events
    def on_new_trade(self, bot: str, f: Mapping[str, Any]) -> List[str]:
        r, now = self.rules, self.clock()
        sym, side = f.get("symbol") or bot, int(f.get("side") or 0)
        entry, stop, qty, risk_money = f.get("entry"), f.get("stop"), f.get("qty"), f.get("risk_money")
        t = self.tally(sym, side)
        s = size_copy(r, sym, qty or 0, risk_money or 0, asset_room=t.asset_room,
                      daily_room=t.daily_room, open_lots=t.open_lots)
        cid = f.get("client_id") or f"{bot}-{now:%Y%m%dT%H%M%S}"
        dist = abs(entry - stop) if entry is not None and stop is not None else 0.0
        mpp = s.per_lot / dist if dist else 0.0     # $ per 1.0 price move per lot (with buffer)
        self.ledger.add(cid, self.source, sym, side, 0.0 if s.skip else s.lots, entry, stop, mpp,
                        "skipped" if s.skip else "pending", now)
        head = f"--- {r.name} ${r.balance:,.0f} ({r.mt5_symbol(sym)}) ---"
        lines = [head]
        if s.skip:
            lines.append(f"SKIP SUGGESTED: {s.reason}.")
        else:
            lines.append(f"Lots: {s.lots:.2f} -> about ${s.risk:,.2f} at the stop "
                         f"(${s.per_lot * r.min_lot:,.2f} per {r.min_lot:.2f} lot, incl. "
                         f"{(r.risk_buffer - 1) * 100:.0f}% for spread/slippage)")
            lines += [f"Note: {n}" for n in s.notes]
            if len(f.get("legs") or []) > 1:
                lines.append("Place ONE order and close part by hand at Target 1: two orders within "
                             "60 s counts as splitting.")
        if t.recent_loss:
            lines.append(f"Same-direction re-entry within {r.same_asset_minutes} min of a ${t.recent_loss:,.2f} "
                         f"loss on {sym}: Alpha adds them up (counted above).")
        lines += self._news_lines(sym, now, f.get("order_type"))
        lines += self._friday_lines(now)
        if r.contract_size(sym) and (is_index(sym) or sym in METAL_CONTRACTS) and sym not in r.contract_sizes:
            lines.append(f"Check: contract size for {r.mt5_symbol(sym)} assumed {r.contract_size(sym):g} "
                         f"per lot; set PROP_CONTRACT_SIZES from MT5's symbol specification.")
        after = self.tally()
        lines.append(f"Per-asset room on {sym}: ${max(t.asset_room - (0 if s.skip else s.risk), 0):,.2f} "
                     f"of ${r.max_asset_loss:,.0f}")
        lines.append(self.tally_line(after))
        lines.append("Unproven bot: no tested edge. Copy only what you can afford to lose.")
        return lines

    def on_fill(self, f: Mapping[str, Any]) -> List[str]:
        cid = f.get("client_id")
        row = self.ledger.get(cid) if cid else None
        if row is None:
            return []
        if row["status"] == "skipped":
            return ["(prop copy: skipped)"]
        now = self.clock()
        kw: Dict[str, Any] = {"status": "open", "opened": now.isoformat()}
        if f.get("price") is not None:
            kw["entry"] = f["price"]
        self.ledger.update(cid, **kw)
        return [f"Prop copy: {row['lots']:.2f} lots"] + self._news_lines(row["symbol"], now, "market")

    def on_stop(self, bot: str, stop: Optional[float]) -> None:
        if stop is None:
            return
        for row in self.ledger.live(self.source, bot):
            self.ledger.update(row["client_id"], stop=stop)

    def on_expired(self, f: Mapping[str, Any]) -> None:
        cid = f.get("client_id")
        row = self.ledger.get(cid) if cid else None
        if row is not None and row["status"] in ("pending", "skipped"):
            self.ledger.update(cid, status="cancelled")

    def on_closed(self, f: Mapping[str, Any]) -> List[str]:
        cid = f.get("client_id")
        row = self.ledger.get(cid) if cid else None
        if row is None:
            return []
        now = self.clock()
        if row["status"] == "skipped" or row["lots"] <= 0:
            self.ledger.update(cid, status="cancelled", closed=now.isoformat())
            return ["Prop copy: you skipped this one (not in the tally)."]
        pnl = self._copy_pnl(row, f)
        self.ledger.update(cid, status="closed", closed=now.isoformat(), pnl=pnl)
        lines = [f"Prop copy ({row['lots']:.2f} lots): about {pnl:+,.2f}"]
        if row["opened"]:
            mins = (now - datetime.fromisoformat(row["opened"])).total_seconds() / 60
            if mins < self.rules.min_duration_minutes:
                lines.append(f"Held only {mins:.1f} min: Alpha wants your average trade above "
                             f"{self.rules.min_duration_minutes:g} min.")
        lines += self._news_lines(row["symbol"], now, "market", closing=True)
        lines.append(self.tally_line())
        return lines

    def _copy_pnl(self, row: Mapping[str, Any], f: Mapping[str, Any]) -> float:
        """The bot's P&L scaled to the copy's size; falls back to price move x size."""
        qty, net = f.get("qty"), f.get("net_pnl")
        units = row["lots"] * self.rules.contract_size(row["symbol"])
        if qty and net is not None:
            return net * units / qty
        if f.get("exit_price") is not None and row["entry"] is not None:
            return ((f["exit_price"] - row["entry"]) * row["side"] * row["money_per_price"] * row["lots"]
                    / self.rules.risk_buffer)
        return 0.0

    # ------------------------------------------------------------ rule checks
    def _news_lines(self, sym: str, now: datetime, order_type: Optional[str], closing: bool = False) -> List[str]:
        if self.news is None:
            return []
        if not self.news.available:
            return ["News check off: no calendar file (run fetch_macro_data.py)."]
        w = timedelta(minutes=self.rules.news_minutes)
        ahead = timedelta(minutes=self.rules.news_warn_minutes)
        pending = (order_type or "market").lower() != "market"
        hits = self.news.between(sym, now - w, now + w + (ahead if pending else timedelta(0)))
        out = []
        for e in hits:
            lo, hi = e.ts - w, e.ts + w
            what = "This close" if closing else ("This entry" if lo <= now <= hi else "A fill of this order")
            out.append(f"NEWS WINDOW: {e.currency} {e.name} at {_t(e.ts)}. {what} falls inside or near "
                       f"{_t(lo)} to {_t(hi)}, where Alpha bars opening and closing (SL/TP fills count).")
        if not closing:
            soon = self.news.between(sym, now + w, now + w + ahead)
            for e in soon:
                if e in hits:
                    continue
                out.append(f"News soon: {e.currency} {e.name} at {_t(e.ts)}. Don't let the stop or target "
                           f"fill between {_t(e.ts - w)} and {_t(e.ts + w)}.")
        return out

    def _friday_lines(self, now: datetime) -> List[str]:
        ny = now.astimezone(NEW_YORK)
        if ny.weekday() == 4 and ny.time() >= self.rules.friday_cutoff_ny:
            last = max(self.rules.friday_alerts_ny) if self.rules.friday_alerts_ny else time(16, 0)
            return [f"FRIDAY: no weekend holds. This copy must be closed by {last:%H:%M} New York "
                    f"today, so a slow trade may be worth skipping."]
        return []

    # ------------------------------------------------------------ reminders
    def tick(self, send: Callable[[str], None]) -> None:
        """Timed reminders (call about once a minute): Friday close, news ahead."""
        r, now = self.rules, self.clock()
        mine = self.ledger.live(self.source)
        ny = now.astimezone(NEW_YORK)
        if ny.weekday() == 4:
            for at in r.friday_alerts_ny:
                start = datetime.combine(ny.date(), at, tzinfo=NEW_YORK)
                key = ("friday", ny.date(), at)
                if start <= ny < start + timedelta(minutes=30) and key not in self._sent:
                    self._sent.add(key)
                    if mine:
                        names = ", ".join(f"{x['symbol']} {x['lots']:.2f} lots"
                                          + (" (order)" if x["status"] == "pending" else "") for x in mine)
                        send(f"FRIDAY CLOSE ({r.name}): close every copy and cancel open orders before the "
                             f"weekend. Open from this bot: {names}. The bot itself may hold over the "
                             f"weekend; your prop copy must not.")
        if self.news is not None and self.news.available and mine:
            w = timedelta(minutes=r.news_minutes)
            for sym in sorted({x["symbol"] for x in mine}):
                for e in self.news.between(sym, now, now + w + timedelta(minutes=r.news_warn_minutes)):
                    key = ("news", sym, e.ts, e.name)
                    if key in self._sent:
                        continue
                    self._sent.add(key)
                    send(f"NEWS AHEAD ({r.name}): {e.currency} {e.name} at {_t(e.ts)}. Your {sym} copy "
                         f"must not open or close between {_t(e.ts - w)} and {_t(e.ts + w)} (SL/TP fills "
                         f"count). Close it before {_t(e.ts - w)}, or accept the risk that a fill in the "
                         f"window breaks the rule.")

    def start(self, send: Callable[[str], None], every: float = 30.0) -> None:
        def loop() -> None:
            while not self._stop.wait(every):
                try:
                    self.tick(send)
                except Exception as e:  # noqa: BLE001 - reminders must never take the bot down
                    print(f"prop desk: reminder failed: {e!r}", file=sys.stderr)
        self._thread = threading.Thread(target=loop, name="prop-desk", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
