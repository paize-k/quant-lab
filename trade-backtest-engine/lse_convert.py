#!/usr/bin/env python
"""Turn London Strategic Edge 1-minute futures bars into the files our labs read.

    python lse_convert.py                    # data/lse/raw/*.csv -> data/lse/...

Input: the raw CSV exports in ``data/lse/raw/`` named
``<SYMBOL>_1m_<from>_<to>.csv`` (SP500, NASDAQ100, and optionally a Dow
symbol), as downloaded on Praise's PC. Chunks of the same symbol are joined
and de-duplicated.

Output (all git-ignored, under ``data/lse/``):

* ``SPX500_USD_M5.csv``, ``NAS100_USD_M5.csv``, ``US30_USD_M5.csv``: 5-minute
  bars in the same layout as the OANDA files (close-labelled UTC index,
  mid OHLC, volume, ``bid_*``/``ask_*``), so ``orb_lab.py``, ``hvn_lab.py``
  and ``ote_lab.py`` run on futures with ``--data-dir data/lse``. The names
  are the CFD ones only so the labs find them; the prices are ES, NQ and YM.
* ``DE30_EUR_M5.csv``: a copy of the OANDA DAX CFD file (if present), so the
  DAX holdout still runs. There is no DAX future in this download.
* ``ES_1min.csv``, ``NQ_1min.csv``: 1-minute bars with an open-labelled
  ``datetime`` column, for ``ledge_lab.py --source lse``.

**Costs.** Futures have no spread in this data, so each bar gets a bid/ask
around the traded price that is wide enough to charge a realistic round trip:
one tick of spread plus the commission, expressed in index points. With
full-size contracts at $4.50 a round trip:

    ES: 0.25 + 4.50 / $50 per point = 0.34 points
    NQ: 0.25 + 4.50 / $20 per point = 0.475 points
    YM: 1.00 + 4.50 / $5  per point = 1.90 points

The OANDA CFD spreads these replace are about 0.5 (SPX500), 1.5 (NAS100) and
3 (US30) points. Micro contracts cost more per point in fees; use
``--micro`` to model MES/MNQ/MYM instead.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

# raw symbol -> (CFD file name the labs look for, short name, tick, $ per point full, $ per point micro)
SYMBOLS = {
    "SP500": ("SPX500_USD", "ES", 0.25, 50.0, 5.0),
    "NASDAQ100": ("NAS100_USD", "NQ", 0.25, 20.0, 2.0),
    "DOW": ("US30_USD", "YM", 1.0, 5.0, 0.5),
    "DOW30": ("US30_USD", "YM", 1.0, 5.0, 0.5),
    "DJ30": ("US30_USD", "YM", 1.0, 5.0, 0.5),
    "DJIA": ("US30_USD", "YM", 1.0, 5.0, 0.5),
    "US30": ("US30_USD", "YM", 1.0, 5.0, 0.5),
    "YM": ("US30_USD", "YM", 1.0, 5.0, 0.5),
}
FEES_FULL, FEES_MICRO = 4.50, 1.90           # $ per contract, round trip


def cost_points(tick: float, per_point: float, fees: float) -> float:
    """Round-trip cost in index points: one tick of spread plus commission."""
    return tick + fees / per_point


def _col(df: pd.DataFrame, *names: str) -> str:
    low = {c.lower().strip(): c for c in df.columns}
    for n in names:
        if n in low:
            return low[n]
    raise SystemExit(f"no column like {names} in {list(df.columns)}")


def read_raw(files) -> pd.DataFrame:
    """Join raw chunks into one open-labelled UTC 1-minute frame."""
    parts = []
    for f in files:
        d = pd.read_csv(f)
        t = _col(d, "timestamp", "datetime", "time", "date", "ts")
        if pd.api.types.is_numeric_dtype(d[t]):
            idx = pd.to_datetime(d[t], unit="ms" if d[t].iloc[0] > 1e11 else "s", utc=True)
        else:
            idx = pd.to_datetime(d[t], utc=True)
        idx = pd.DatetimeIndex(idx)
        out = pd.DataFrame({k: pd.to_numeric(d[_col(d, k, k[0])], errors="coerce").values
                            for k in ("open", "high", "low", "close")}, index=idx)
        out["volume"] = pd.to_numeric(d[_col(d, "volume", "vol", "v")], errors="coerce").fillna(0).values
        parts.append(out)
    df = pd.concat(parts).sort_index()
    df = df[~df.index.duplicated(keep="last")].dropna(subset=["open", "high", "low", "close"])
    return df


def to_m5(m1: pd.DataFrame, label: str) -> pd.DataFrame:
    """5-minute bars labelled by their close time, like the OANDA files."""
    open_idx = m1.index if label == "open" else m1.index - pd.Timedelta(minutes=1)
    x = m1.set_axis(open_idx)
    agg = x.resample("5min", label="right", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    return agg.dropna(subset=["open"])


def with_cost(df: pd.DataFrame, cost: float) -> pd.DataFrame:
    out = df.copy()
    half = cost / 2
    for f in ("open", "high", "low", "close"):
        out[f"bid_{f}"] = (out[f] - half).round(4)
        out[f"ask_{f}"] = (out[f] + half).round(4)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default=str(HERE / "data" / "lse" / "raw"))
    ap.add_argument("--out", default=str(HERE / "data" / "lse"))
    ap.add_argument("--label", choices=["open", "close"], default="open",
                    help="what the raw timestamps mark: the bar's open (default) or its close")
    ap.add_argument("--micro", action="store_true", help="model micro contracts (MES/MNQ/MYM) costs")
    a = ap.parse_args(argv)
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    groups = {}
    for f in sorted(raw.glob("*.csv")):
        sym = re.split(r"_1m_|_1min", f.stem, maxsplit=1)[0].upper()
        if sym in SYMBOLS:
            groups.setdefault(sym, []).append(f)
        else:
            print(f"skip {f.name}: unknown symbol {sym}")
    if not groups:
        raise SystemExit(f"no raw files for {sorted(set(SYMBOLS))} in {raw}")

    for sym, files in groups.items():
        cfd, short, tick, pp_full, pp_micro = SYMBOLS[sym]
        cost = cost_points(tick, pp_micro, FEES_MICRO) if a.micro else cost_points(tick, pp_full, FEES_FULL)
        m1 = read_raw(files)
        m5 = with_cost(to_m5(m1, a.label), cost)
        m5.index.name = "time"
        m5.to_csv(out / f"{cfd}_M5.csv")
        one = m1.set_axis(m1.index if a.label == "open" else m1.index - pd.Timedelta(minutes=1))
        one = one.tz_convert("UTC").tz_localize(None)
        one.index.name = "datetime"
        one.to_csv(out / f"{short}_1min.csv")
        jumps = (m1["open"] / m1["close"].shift() - 1).abs()
        print(f"{sym} -> {cfd}_M5.csv ({len(m5):,} bars) + {short}_1min.csv ({len(m1):,} bars), "
              f"{m1.index[0]:%Y-%m-%d} to {m1.index[-1]:%Y-%m-%d}, cost {cost:.3f} pts round trip, "
              f"{int((jumps > 0.01).sum())} bar-to-bar gaps over 1% (rolls/halts)")

    dax = HERE / "data" / "oanda" / "DE30_EUR_M5.csv"
    if dax.exists():
        shutil.copyfile(dax, out / dax.name)
        print("copied the OANDA DAX CFD file for the DAX holdout")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
