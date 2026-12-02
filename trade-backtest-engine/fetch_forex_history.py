#!/usr/bin/env python
"""Download historical bid/ask candles from OANDA to CSV files for backtests.

Uses the same .env credentials as the bot (read-only market data: no orders,
no account changes), so it is safe to run while the bot is running.

    python fetch_forex_history.py --pairs EUR_USD --granularity M5,M15 --days 365

Files land in data/oanda/<PAIR>_<GRANULARITY>.csv (git-ignored). Re-running
replaces them with a fresh download.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd  # noqa: E402

from quant_lab.core.env import load_env  # noqa: E402
from quant_lab.forex.data.oanda import candles_from_oanda  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent / "data" / "oanda"
PAGE = 5000  # OANDA's maximum candles per request


def fetch(client, pair: str, gran: str, start: datetime) -> pd.DataFrame:
    frames, cursor = [], start
    while True:
        data = client.request("GET", f"/v3/instruments/{pair}/candles", params={
            "price": "BA", "granularity": gran, "count": PAGE,
            "from": cursor.strftime("%Y-%m-%dT%H:%M:%SZ"), "includeFirst": "false",
            # H1/H4/D: align candles to UTC midnight so a daily bar closes at
            # 00:00 UTC, outside the 21:00-23:00 rollover window
            "alignmentTimezone": "UTC", "dailyAlignment": 0})
        candles = data.get("candles", [])
        if not candles:
            break
        frames.append(candles_from_oanda(data, gran))
        last_open = pd.Timestamp(candles[-1]["time"]).tz_convert("UTC").to_pydatetime()
        print(f"  {pair} {gran}: up to {last_open:%Y-%m-%d %H:%M} UTC", file=sys.stderr)
        # OANDA can return slightly fewer than ``count`` (e.g. 4,999), so only
        # stop when a page makes no progress or reaches the present.
        if last_open <= cursor or last_open >= datetime.now(timezone.utc) - timedelta(hours=1):
            break
        cursor = last_open
        time.sleep(0.2)  # stay well under OANDA's rate limit
    df = pd.concat(frames) if frames else pd.DataFrame()
    return df[~df.index.duplicated(keep="last")].sort_index()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default="EUR_USD")
    ap.add_argument("--granularity", default="M5,M15")
    ap.add_argument("--days", type=int, default=365)
    ap.add_argument("--live", action="store_true", help="use the live server's prices (still read-only)")
    a = ap.parse_args(argv)
    load_env()
    from quant_lab.forex.execution.oanda import OandaClient
    client = OandaClient(live=a.live)
    start = datetime.now(timezone.utc) - timedelta(days=a.days)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for pair in [p.strip().upper() for p in a.pairs.split(",") if p.strip()]:
        for gran in [g.strip().upper() for g in a.granularity.split(",") if g.strip()]:
            df = fetch(client, pair, gran, start)
            path = OUT_DIR / f"{pair}_{gran}.csv"
            df.to_csv(path)
            print(f"{path}: {len(df):,} candles", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
