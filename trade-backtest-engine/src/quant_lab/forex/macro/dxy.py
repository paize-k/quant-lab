"""The US dollar index (DXY), rebuilt from FX candles.

ICE's DXY is a fixed geometric average of six dollar rates:

    DXY = 50.14348112 * EURUSD^-0.576 * USDJPY^0.136 * GBPUSD^-0.119
                      * USDCAD^0.091 * USDSEK^0.042 * USDCHF^0.036

Building it from our own candles means it is known at exactly the same time
as the prices we trade (no publication lag, no extra download). USD/SEK is
not in the default data set; without it the index is off by a slowly varying
factor of about USDSEK^0.042, which hardly moves a trend signal. Pass a
USD_SEK column to get the exact formula.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quant_lab.forex.macro.pit import PointInTime

DXY_CONSTANT = 50.14348112
DXY_WEIGHTS = {"EUR_USD": -0.576, "USD_JPY": 0.136, "GBP_USD": -0.119,
               "USD_CAD": 0.091, "USD_SEK": 0.042, "USD_CHF": 0.036}


def dxy_from_closes(close: pd.DataFrame) -> pd.Series:
    """DXY from a frame of closes with pair columns (EUR_USD, USD_JPY, ...).
    Pairs that are missing are left out of the product."""
    need = [p for p in ("EUR_USD", "USD_JPY", "GBP_USD") if p not in close]
    if need:
        raise ValueError(f"DXY needs at least EUR_USD, USD_JPY and GBP_USD; missing {need}")
    log = sum(w * np.log(close[p]) for p, w in DXY_WEIGHTS.items() if p in close)
    return (DXY_CONSTANT * np.exp(log)).dropna().rename("DXY")


def dxy_trend(dxy: pd.Series, sma_days: int = 100) -> PointInTime:
    """+1 when the dollar index is above its ``sma_days`` simple moving average,
    -1 when below. ``dxy`` must be indexed by the time each close was known
    (daily closes labelled at the end of the day, as ``daily_panel`` does)."""
    sma = dxy.rolling(sma_days, min_periods=sma_days).mean()
    sign = np.sign(dxy - sma).where(sma.notna())
    return PointInTime(sign)
