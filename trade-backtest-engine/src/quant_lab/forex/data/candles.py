"""Bid/ask-aware candles and rollover filters for the forex engine (UTC).

The engine fills buys on the ask and sells on the bid, so candles should
carry both sides. Three ways to get them:

* ``quotes_to_candles``: from tick or quote data with ``bid`` / ``ask``.
* ``candles_from_oanda`` (see ``oanda.py``): OANDA v20 ``price="BA"`` candles.
* ``add_modeled_spread``: mid-only data plus a modelled spread from the pair's
  cost profile, widened during the 21:00-23:00 UTC rollover window.

Every function returns a DataFrame indexed by bar *close* time in UTC with
``open/high/low/close`` (mid) and ``bid_*`` / ``ask_*`` columns, ready for
``core.data.bars_from_dataframe``.
"""

from __future__ import annotations

from datetime import date
from typing import Iterable

import numpy as np
import pandas as pd

from quant_lab.forex.config.pairs import ForexPairSpec
from quant_lab.forex.config.sessions import ROLLOVER

SIDES = ("bid", "ask")
OHLC = ("open", "high", "low", "close")


def _utc(index: pd.Index) -> pd.DatetimeIndex:
    idx = pd.DatetimeIndex(index)
    return idx.tz_localize("UTC") if idx.tz is None else idx.tz_convert("UTC")


def quotes_to_candles(quotes: pd.DataFrame, rule: str = "15min") -> pd.DataFrame:
    """Aggregate tick/quote rows with ``bid`` and ``ask`` columns into
    close-labelled bid, ask and mid OHLC candles. ``volume`` = tick count."""
    q = quotes.copy()
    q.index = _utc(q.index)
    out = {}
    for side in SIDES:
        r = q[side].resample(rule, label="right", closed="right")
        o = r.ohlc()
        for f in OHLC:
            out[f"{side}_{f}"] = o[f]
    df = pd.DataFrame(out)
    for f in OHLC:
        df[f] = (df[f"bid_{f}"] + df[f"ask_{f}"]) / 2
    df["volume"] = q["bid"].resample(rule, label="right", closed="right").count()
    return df.dropna(subset=["bid_close", "ask_close"])


def rollover_mask(index: pd.Index) -> np.ndarray:
    """True for bars whose close time is inside the 21:00-23:00 UTC window."""
    return np.array([ROLLOVER.contains(ts.to_pydatetime()) for ts in _utc(index)], dtype=bool)


def add_modeled_spread(df: pd.DataFrame, pair: ForexPairSpec, widen_in_rollover: bool = True) -> pd.DataFrame:
    """Add ``bid_*`` / ``ask_*`` columns to mid OHLC using the pair's spread.

    The spread is the profile's ``typical_spread_pips``, multiplied by
    ``rollover_spread_multiplier`` in the rollover window. Bid = mid - half,
    ask = mid + half, rounded to the pair's quote precision.
    """
    out = df.copy()
    out.index = _utc(out.index)
    spread = np.full(len(out), pair.pips_to_price(pair.spread_pips()))
    if widen_in_rollover:
        spread = np.where(rollover_mask(out.index), pair.pips_to_price(pair.spread_pips(True)), spread)
    half = spread / 2
    for f in OHLC:
        out[f"bid_{f}"] = (out[f] - half).round(pair.price_precision)
        out[f"ask_{f}"] = (out[f] + half).round(pair.price_precision)
    return out


def triple_swap_dates(dates: Iterable[date], pair: ForexPairSpec) -> list:
    """The dates in ``dates`` whose rollover books three nights of swap."""
    return [d for d in dates if pair.swap_nights(d) == 3]


def spread_in_pips(df: pd.DataFrame, pair: ForexPairSpec) -> pd.Series:
    """Close-time spread in pips, e.g. to check how much it widens at rollover."""
    return (df["ask_close"] - df["bid_close"]) / pair.pip_size
