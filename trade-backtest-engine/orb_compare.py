#!/usr/bin/env python
"""Compare the ORB paper bot's live trades with the backtest on the same days.

    python fetch_forex_history.py --pairs NAS100_USD,SPX500_USD --granularity M5 --days 200
    python orb_compare.py                       # reads forex_orb.db, prints a day-by-day table
    python orb_compare.py --since 2027-01-05    # only from that day

The backtest runs the bot's frozen setting (``ORB_FROZEN`` in run_forex_bot.py)
on the downloaded candles, then both trade lists are matched by New York
trading day. What to look for (docs/theory/orb-paper-bot.md, section 5):

* **same days, same direction**: anything else is a bug, a missed session
  (bot was off) or a data difference worth reading the events log for;
* **entry slippage** in index points: live fill minus backtest fill;
* **R per trade** live vs backtest. The forward test asks whether live R
  stays positive after costs, not whether it equals the backtest.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE))

NY = ZoneInfo("America/New_York")


@dataclass
class Row:
    day: date
    side: int
    entry: float
    exit: float
    r: Optional[float]
    reason: str


def _client_ts(client_id: str) -> Optional[datetime]:
    """Bar time the bot wrote into the order id, e.g. NAS100_USD-20261204T144500-123."""
    try:
        return datetime.strptime(client_id.split("-")[1], "%Y%m%dT%H%M%S").replace(tzinfo=timezone.utc)
    except (IndexError, ValueError):
        return None


def live_trades(db: Path, sym: str) -> List[Row]:
    from quant_lab.core.live import StateStore
    st = StateStore(db, sym)
    out = []
    for t in st.trades():
        ts = _client_ts(t["client_id"])
        if ts is None or t["entry_price"] is None:
            continue
        b = st.db.execute("SELECT risk_money FROM brackets WHERE client_id=?", (t["client_id"],)).fetchone()
        risk = b["risk_money"] if b and b["risk_money"] else None
        out.append(Row(ts.astimezone(NY).date(), int(t["side"]), t["entry_price"], t["exit_price"],
                       t["net_pnl"] / risk if risk else None, t["exit_reason"] or ""))
    return out


def backtest_trades(sym: str, data_dir: Path) -> List[Row]:
    from backtest_report import _bars, load_candles
    from quant_lab.forex.config import get_pair
    from quant_lab.forex.engine import run_backtest
    from quant_lab.forex.strategies.orb import OpeningRangeBreakout
    from run_forex_bot import ORB_FROZEN
    res = run_backtest(OpeningRangeBreakout(**ORB_FROZEN), _bars(load_candles(sym, "M5", data_dir), sym),
                       get_pair(sym), 100_000.0)
    return [Row(t.entry_ts.astimezone(NY).date(), int(t.side), t.entry_price, t.exit_price,
                t.r_multiple if t.initial_risk else None, t.exit_reason) for t in res.trades]


def compare(live: List[Row], bt: List[Row], since: date, until: date) -> Dict[str, object]:
    lv = {r.day: r for r in live if since <= r.day <= until}
    bk = {r.day: r for r in bt if since <= r.day <= until}
    rows, same, flipped, slip = [], 0, 0, []
    for d in sorted(set(lv) | set(bk)):
        a, b = lv.get(d), bk.get(d)
        if a and b:
            if a.side == b.side:
                same += 1
                slip.append((a.entry - b.entry) * a.side)   # + = live paid more than the backtest
            else:
                flipped += 1
        rows.append((d, a, b))
    lr = [r.r for r in lv.values() if r.r is not None]
    br = [r.r for r in bk.values() if r.r is not None]
    return {"rows": rows, "same": same, "flipped": flipped, "live_only": len(set(lv) - set(bk)),
            "bt_only": len(set(bk) - set(lv)), "slip": sum(slip) / len(slip) if slip else None,
            "live_r": sum(lr) / len(lr) if lr else None, "bt_r": sum(br) / len(br) if br else None,
            "n_live": len(lv), "n_bt": len(bk)}


def _fmt(r: Optional[Row]) -> str:
    if r is None:
        return f"{'-':<28}"
    rr = "  n/a" if r.r is None else f"{r.r:+5.2f}R"
    return f"{'BUY ' if r.side > 0 else 'SELL'} {r.entry:>9.1f} {rr} {r.reason[:8]:<8}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="forex_orb.db")
    ap.add_argument("--pairs", default="NAS100_USD,SPX500_USD")
    ap.add_argument("--data-dir", default=str(HERE / "data" / "oanda"))
    ap.add_argument("--since", default=None, help="first New York day to compare (default: first live trade)")
    a = ap.parse_args(argv)
    db = Path(a.db)
    if not db.exists():
        print(f"no database {db}: run the ORB bot first (run_forex_bot.py --strategy orb --broker oanda)",
              file=sys.stderr)
        return 2
    for sym in [s.strip().upper() for s in a.pairs.split(",") if s.strip()]:
        live = live_trades(db, sym)
        try:
            bt = backtest_trades(sym, Path(a.data_dir))
        except SystemExit as e:                 # load_candles: file missing, with the fetch command
            print(f"{sym}: {e}", file=sys.stderr)
            continue
        if not live:
            print(f"\n{sym}: no live trades yet")
            continue
        since = date.fromisoformat(a.since) if a.since else min(r.day for r in live)
        until = max(r.day for r in bt) if bt else since
        c = compare(live, bt, since, until)
        print(f"\n{sym}  {since} to {until}")
        print(f"{'day':<11} {'live':<28} {'backtest':<28}")
        for d, lv, bk in c["rows"]:
            flag = "" if (lv and bk and lv.side == bk.side) else "  <-- differs"
            print(f"{d.isoformat():<11} {_fmt(lv)} {_fmt(bk)}{flag}")
        slip = "n/a" if c["slip"] is None else f"{c['slip']:+.2f} points"
        f = lambda x: "n/a" if x is None else f"{x:+.3f}R"  # noqa: E731
        print(f"same day and direction {c['same']}, opposite {c['flipped']}, live only {c['live_only']}, "
              f"backtest only {c['bt_only']}; avg entry slippage {slip}")
        print(f"avg R after costs: live {f(c['live_r'])} ({c['n_live']} trades), "
              f"backtest {f(c['bt_r'])} ({c['n_bt']} trades)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
