#!/usr/bin/env python
"""Clean up fills that bots on one OANDA account copied from each other
(before the 4 Dec 2026 fix). Looks first, changes nothing unless --apply:

    python repair_shared_account.py                     # checks forex_orb.db and forex_donchian.db
    python repair_shared_account.py --apply             # fixes them (a .bak copy is saved first)
    python repair_shared_account.py --db forex_orb.db   # just one file

Stop the bots first (Control tab or Ctrl+C), run it, then start them again:
the restart re-checks each bot's state with OANDA. See
quant_lab/core/live/repair.py for exactly what it changes.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from quant_lab.core.live.repair import describe, repair  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", action="append", help="state file (repeatable); default: the multi-bot files")
    ap.add_argument("--apply", action="store_true", help="write the fixes (otherwise only report)")
    a = ap.parse_args(argv)
    for db in a.db or ["forex_orb.db", "forex_donchian.db"]:
        p = Path(db)
        if not p.is_file():
            print(f"{db}: not found, skipped")
            continue
        plan = repair(p, apply=a.apply)
        print(f"{db}:")
        for line in describe(plan):
            print(f"  {line}")
        if plan["backup"]:
            print(f"  fixed; backup saved as {Path(plan['backup']).name}")
        elif not a.apply and (plan["duplicate_fills"] or plan["stray_events"] or plan["trades"]):
            print("  (nothing changed: run again with --apply to fix)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
