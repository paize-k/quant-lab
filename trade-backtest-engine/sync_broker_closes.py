#!/usr/bin/env python
"""Book trades OANDA closed while their bot was stopped (e.g. after a kill
switch), so the bot's file and the dashboard agree with OANDA. Looks first,
changes nothing unless --apply:

    python sync_broker_closes.py                       # check every OANDA bot file
    python sync_broker_closes.py --db forex_state.db --apply   # book them (a .bak is saved first)

Only use --apply on a file whose bot is NOT running. A running bot books its
own closes when its next bar closes (up to an hour for the H1 gold bot), so a
close it finds for a running bot is usually just waiting for that. Only GET requests go to OANDA. Details:
src/quant_lab/forex/execution/sync_closes.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from quant_lab.dashboard.unrealised import ACCOUNT_ENV, credentials  # noqa: E402
from quant_lab.forex.execution import sync_closes as S  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", action="append", help="state file (repeatable); default: every OANDA bot file here")
    ap.add_argument("--bot", action="append", help="only these bots (e.g. EUR_USD)")
    ap.add_argument("--apply", action="store_true", help="book what OANDA closed (otherwise only report)")
    a = ap.parse_args(argv)
    if a.apply and not a.db:
        print("--apply needs --db: name the file(s) of bots that are stopped", file=sys.stderr)
        return 2
    from quant_lab.forex.execution.oanda import OandaClient
    code = 0
    for name in a.db or [d for d in ACCOUNT_ENV if (HERE / d).is_file()]:
        db = Path(name) if Path(name).is_file() else HERE / name
        if not db.is_file():
            print(f"{name}: not found, skipped")
            continue
        cred = credentials(db.name)
        if not cred:
            print(f"{db.name}: no OANDA token/account for it in .env, skipped")
            continue
        req = OandaClient(token=cred["token"], account_id=cred["account_id"], retries=2, on_retry=None).request
        items = S.plan(db, req, a.bot)
        print(f"{db.name}:")
        for line in S.describe(items):
            print(f"  {line}")
        if a.apply:
            backup = S.apply(db, items)
            if backup:
                print(f"  booked. Backup of the old file: {backup.name}")
        elif any(x["fills"] for x in items):
            code = 1
    return code


if __name__ == "__main__":
    raise SystemExit(main())
