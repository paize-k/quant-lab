#!/usr/bin/env python
"""Download free 1-minute CME index futures bars (real exchange volume).

    python fetch_cme_1m.py            # ES, NQ, MES, MNQ 1-minute + ES 1-second sample

Source: the public GitHub dataset axb0306/cme-futures-ohlc (bars pulled from
the TopstepX API; June 2026 contracts M26, 2026-01-20 to 2026-04-15, times in
UTC, bars labelled by their open time). It is a third-party dataset: no
licence is stated, so keep it for personal research and do not redistribute.
Files land in data/cme_1m/ and data/cme_1s/ (git-ignored).

For a longer test you need more history. Options, cheapest first:
  * OANDA SPX500_USD / NAS100_USD M1 (tick volume only, a proxy):
        python fetch_forex_history.py --pairs SPX500_USD,NAS100_USD --granularity M1 --days 730
        python ledge_lab.py --source oanda
  * Databento CME Globex MDP3, schema ohlcv-1m, ES.c.0 / NQ.c.0 (real volume,
    paid per GB; a few years of 1-minute ES+NQ is a small download).
"""

from __future__ import annotations

import sys
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/axb0306/cme-futures-ohlc/main"
HERE = Path(__file__).resolve().parent
FILES = {
    "cme_1m": [f"{s}/{s}_1min_20260120_20260415.csv" for s in ("ES", "NQ", "MES", "MNQ")],
    "cme_1s": ["ES/ES_tick_20260309_20260415.csv"],
}


def main() -> int:
    for folder, names in FILES.items():
        out = HERE / "data" / folder
        out.mkdir(parents=True, exist_ok=True)
        for name in names:
            dest = out / Path(name).name
            if dest.exists():
                print(f"{dest} already there", file=sys.stderr)
                continue
            print(f"downloading {name} ...", file=sys.stderr)
            urllib.request.urlretrieve(f"{BASE}/{name}", dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
