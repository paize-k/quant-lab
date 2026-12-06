#!/usr/bin/env python
"""Look at or fix the prop-account tally behind the Telegram alerts.

The alerts assume you copied every trade at the suggested size. When you
didn't, tell the tally, or its "room left" numbers drift away from MT5:

    python prop_ledger.py                       # open copies and room left
    python prop_ledger.py skip  ID              # you did not take this trade
    python prop_ledger.py lots  ID 0.05         # you took a different size
    python prop_ledger.py close ID -12.40       # you closed it yourself, at this P&L

ID is the start of the trade id shown by the status listing (any unique
prefix). The settings come from the PROP_* lines in .env.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from quant_lab.core.env import load_env  # noqa: E402
from quant_lab.core.live.prop import PropDesk, open_risk  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", nargs="?", default="status", choices=["status", "skip", "lots", "close"])
    ap.add_argument("id", nargs="?")
    ap.add_argument("value", nargs="?", type=float)
    a = ap.parse_args(argv)
    load_env()
    desk = PropDesk.from_env(os.environ, source="cli", root=Path(__file__).resolve().parent)
    if desk is None:
        print("Set PROP_BALANCE (and the other PROP_* settings) in .env first.", file=sys.stderr)
        return 2
    led = desk.ledger
    if a.action != "status":
        if not a.id:
            print("Give the trade id (or the start of it).", file=sys.stderr)
            return 2
        rows = led.find(a.id)
        if len(rows) != 1:
            print(f"{len(rows)} trades match {a.id!r}; give more of the id.", file=sys.stderr)
            return 2
        cid = rows[0]["client_id"]
        now = datetime.now(timezone.utc).isoformat()
        if a.action == "skip":
            led.update(cid, status="cancelled", lots=0.0)
        elif a.action == "lots":
            if a.value is None or a.value < 0:
                print("Give the lots you took, e.g. 0.05.", file=sys.stderr)
                return 2
            led.update(cid, lots=a.value)
        else:
            if a.value is None:
                print("Give the P&L of your copy, e.g. -12.40.", file=sys.stderr)
                return 2
            led.update(cid, status="closed", closed=now, pnl=a.value)
        print(f"{a.action}: {cid} updated")
    r = desk.rules
    print(f"{r.name} ${r.balance:,.0f}   (ledger {led.path})")
    live = led.live()
    if not live:
        print("No open copies or pending orders.")
    for x in live:
        print(f"  {x['client_id']}  {x['symbol']:<11} {'BUY ' if x['side'] > 0 else 'SELL'} {x['lots']:.2f} lots "
              f"{x['status']:<7} risk ${open_risk(x):,.2f}")
    print(desk.tally_line())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
