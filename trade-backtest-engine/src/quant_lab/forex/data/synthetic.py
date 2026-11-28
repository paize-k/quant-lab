"""Synthetic 24-hour FX bars for tests and demos (UTC).

Random walk with session-dependent volatility (quiet Asia, busy London and
the London/NY overlap), occasional trend days and a mid price only; pass the
result through ``add_modeled_spread`` for bid/ask. Not market data.
"""

from __future__ import annotations

from datetime import date, datetime, time, timedelta, timezone
from typing import Optional

import numpy as np
import pandas as pd

from quant_lab.forex.config.pairs import ForexPairSpec


def _session_vol(t: time) -> float:
    h = t.hour + t.minute / 60
    if 0 <= h < 7:
        return 0.5      # Asian
    if 13 <= h < 17:
        return 1.6      # London/NY overlap
    if 7 <= h < 21:
        return 1.1
    return 0.4          # late NY / rollover


def synthetic_fx(
    pair: ForexPairSpec,
    start: date = date(2026, 1, 5),
    days: int = 60,
    bar_minutes: int = 15,
    start_price: Optional[float] = None,
    daily_vol: float = 0.006,
    seed: Optional[int] = 7,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    price = start_price or (150.0 if pair.quote == "JPY" else 1.10)
    per_day = 24 * 60 // bar_minutes
    rows, idx = [], []
    d, made = start, 0
    while made < days:
        if d.weekday() < 5:
            made += 1
            trend = rng.random() < 0.35
            drift = rng.choice([-1, 1]) * daily_vol * 0.5 / per_day if trend else 0.0
            sigma = daily_vol / np.sqrt(per_day)
            anchor = price
            for k in range(per_day):
                ts = datetime.combine(d, time(0), tzinfo=timezone.utc) + timedelta(minutes=bar_minutes * (k + 1))
                s = sigma * _session_vol((ts - timedelta(minutes=1)).time())
                ret = drift + rng.normal(0, s)
                if not trend:
                    ret -= 0.01 * (price - anchor) / anchor
                o, c = price, price * (1 + ret)
                wick = abs(rng.normal(0, s)) * o
                rows.append((o, max(o, c) + wick, min(o, c) - wick, c, float(rng.integers(50, 500))))
                idx.append(ts)
                price = c
        d += timedelta(days=1)
    df = pd.DataFrame(rows, index=pd.DatetimeIndex(idx), columns=["open", "high", "low", "close", "volume"])
    return df.round(pair.price_precision + 1)
