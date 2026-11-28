"""Parse OANDA v20 candle responses into engine-ready bid/ask candles.

This module only *parses*; it never calls the network, so it works with a
saved JSON file as well as with a live response. Request candles with
``price="BA"`` (bid and ask) or ``"MBA"``:

    GET /v3/instruments/EUR_USD/candles?price=BA&granularity=M15&count=5000

OANDA timestamps are candle *open* times; this parser shifts them to the
close time and drops the still-forming (``complete: false``) candle.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence, Union

import pandas as pd

GRANULARITY = {
    "S5": "5s", "S10": "10s", "S15": "15s", "S30": "30s",
    "M1": "1min", "M2": "2min", "M4": "4min", "M5": "5min", "M10": "10min", "M15": "15min",
    "M30": "30min", "H1": "1h", "H2": "2h", "H3": "3h", "H4": "4h", "H6": "6h", "H8": "8h",
    "H12": "12h", "D": "1D",
}


def candles_from_oanda(payload: Union[Mapping[str, Any], Sequence[Mapping[str, Any]]],
                       granularity: str | None = None, include_incomplete: bool = False) -> pd.DataFrame:
    """``payload`` is the response dict (with ``candles`` and ``granularity``)
    or just its ``candles`` list."""
    if isinstance(payload, Mapping):
        candles = payload.get("candles", [])
        granularity = granularity or payload.get("granularity")
    else:
        candles = payload
    if granularity not in GRANULARITY:
        raise ValueError(f"unknown or missing granularity {granularity!r}")
    step = pd.Timedelta(GRANULARITY[granularity])

    rows, idx = [], []
    for c in candles:
        if not include_incomplete and not c.get("complete", True):
            continue
        row = {"volume": float(c.get("volume", 0))}
        for side, key in (("bid", "bid"), ("ask", "ask"), ("mid", "mid")):
            if key in c:
                for f, k in (("open", "o"), ("high", "h"), ("low", "l"), ("close", "c")):
                    row[f"{side}_{f}"] = float(c[key][k])
        idx.append(pd.Timestamp(c["time"]).tz_convert("UTC") + step)
        rows.append(row)
    df = pd.DataFrame(rows, index=pd.DatetimeIndex(idx, name="ts"))
    if df.empty:
        return df
    for f in ("open", "high", "low", "close"):
        if f"mid_{f}" in df:
            df[f] = df.pop(f"mid_{f}")
        elif f"bid_{f}" in df and f"ask_{f}" in df:
            df[f] = (df[f"bid_{f}"] + df[f"ask_{f}"]) / 2
        else:
            raise ValueError("candles need bid+ask or mid prices")
    return df.sort_index()
