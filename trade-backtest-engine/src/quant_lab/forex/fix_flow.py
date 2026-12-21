"""The dollar around the FX fixes (Krohn, Mueller & Whelan, "Foreign Exchange
Fixings and Returns Around the Clock", *Journal of Finance* 2024).

Funds and companies buy dollars at the daily fixes: the ECB reference rate
(14:15 Frankfurt = 13:15 London) and the WM/Refinitiv 4pm London fix. The
paper finds the dollar rises against other currencies in the hours before
those fixes and gives it back afterwards, so on an average day:

* **morning leg**: long the dollar from ~07:00 London to the ECB fix,
* **evening leg**: short the dollar from the 4pm fix to ~22:00 London.

``window_trades`` turns one window into one trade per London weekday:
enter at the close of the bar ending at ``start`` (local time), exit at the
close of the bar ending at ``end``. Long pays the ask and sells the bid.
``usd_side`` is the dollar direction (+1 long USD); on EUR_USD that is a
short. Returns are basis points of price, 1x notional. Every trade closes
before the 17:00 New York rollover, so there is no financing.

``mode``: ``rule`` (as above), ``reverse``, ``coin`` (random direction per
day, from ``rng``).
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

LONDON = "Europe/London"


def usd_sign(inst: str) -> int:
    """+1 when the pair rises with the dollar (USD_JPY), -1 when it falls
    (EUR_USD), 0 for a cross with no dollar leg."""
    base, quote = inst.split("_")
    return 1 if base == "USD" else -1 if quote == "USD" else 0


def marks(df: pd.DataFrame, minute: int, tz: str = LONDON) -> pd.DataFrame:
    """Bid/ask/mid close of the bar ending at ``minute`` after local midnight,
    one row per local date (Mon-Fri)."""
    t = df.index.tz_convert(tz)
    sel = (t.hour * 60 + t.minute).to_numpy() == minute
    day = t[sel].tz_localize(None).normalize()
    out = pd.DataFrame({"bid": df["bid_close"].to_numpy()[sel], "ask": df["ask_close"].to_numpy()[sel],
                        "mid": df["close"].to_numpy()[sel]}, index=day)
    out = out[~out.index.duplicated()]
    return out[out.index.dayofweek < 5]


def window_trades(df: pd.DataFrame, inst: str, start: int, end: int, usd_side: int,
                  mode: str = "rule", rng: Optional[np.random.Generator] = None,
                  tz: str = LONDON) -> pd.DataFrame:
    """One trade per day from ``start`` to ``end`` (minutes after local
    midnight). Columns: side, bps_mid, bps_net; index = local date."""
    a, b = marks(df, start, tz), marks(df, end, tz)
    j = a.join(b, lsuffix="_in", rsuffix="_out", how="inner").dropna()
    sign = usd_sign(inst) or 1   # crosses: "usd_side" is read as the pair's side
    side = np.full(len(j), usd_side * sign, dtype=float)
    if mode == "reverse":
        side = -side
    elif mode == "coin":
        side = (rng or np.random.default_rng()).choice([-1.0, 1.0], len(j))
    mid = (j["mid_out"] / j["mid_in"] - 1) * side
    entry = np.where(side > 0, j["ask_in"], j["bid_in"])
    exit_ = np.where(side > 0, j["bid_out"], j["ask_out"])
    net = (exit_ / entry - 1) * side
    return pd.DataFrame({"side": side, "bps_mid": mid.to_numpy() * 1e4, "bps_net": net * 1e4}, index=j.index)


def legs_trades(df: pd.DataFrame, inst: str, morning=None, evening=None, mode: str = "rule",
                rng: Optional[np.random.Generator] = None) -> pd.DataFrame:
    """The morning leg (long USD, (start, end)) and/or the evening leg
    (short USD, (start, end)), as one table of trades."""
    parts = []
    if morning:
        parts.append(window_trades(df, inst, morning[0], morning[1], +1, mode, rng))
    if evening:
        parts.append(window_trades(df, inst, evening[0], evening[1], -1, mode, rng))
    return pd.concat(parts).sort_index() if parts else pd.DataFrame(columns=["side", "bps_mid", "bps_net"])
