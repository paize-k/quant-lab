"""30-minute TPO (time price opportunity) profile.

A TPO profile counts *time*, not volume: every 30-minute period gets a letter
and each price bin the period traded through gets that letter once. Bins with
many letters are where the market spent time ("accepted" prices); bins with a
single letter are **single prints**, prices the market went through in one
period and never came back to.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd


@dataclass
class TPOProfile:
    bin_size: float
    lo_bin: int
    counts: np.ndarray       # number of 30-minute periods that touched each bin

    @property
    def prices(self) -> np.ndarray:
        return (self.lo_bin + np.arange(self.counts.size) + 0.5) * self.bin_size

    @property
    def high(self) -> float:
        return (self.lo_bin + self.counts.size) * self.bin_size

    @property
    def low(self) -> float:
        return self.lo_bin * self.bin_size

    def upper_share(self) -> float:
        """Share of TPOs above the midpoint of the range (0.5 = balanced).
        Above 0.5 means price was accepted in the upper half (bullish)."""
        c = self.counts.astype(float)
        if c.sum() == 0:
            return 0.5
        mid = (self.high + self.low) / 2
        p = self.prices
        up, dn = c[p > mid].sum(), c[p < mid].sum()
        return float(up / (up + dn)) if up + dn > 0 else 0.5


def build_tpo(df: pd.DataFrame, bin_size: float, period: str = "30min") -> TPOProfile:
    """``df``: 1-minute bars (high/low) with a tz-aware index, one session."""
    if df.empty:
        return TPOProfile(bin_size, 0, np.zeros(0, int))
    g = df.groupby(df.index.floor(period))
    hi = g["high"].max().to_numpy()
    lo = g["low"].min().to_numpy()
    lo_b = np.floor(lo / bin_size + 1e-9).astype(np.int64)
    hi_b = np.maximum(np.floor(hi / bin_size - 1e-9).astype(np.int64), lo_b)
    base = int(lo_b.min())
    counts = np.zeros(int(hi_b.max()) - base + 1, int)
    for a, b in zip(lo_b - base, hi_b - base):
        counts[a:b + 1] += 1
    return TPOProfile(bin_size, base, counts)


def single_print_zones(t: TPOProfile, min_bins: int = 2) -> List[Tuple[float, float]]:
    """(low, high) price zones of at least ``min_bins`` consecutive bins with a
    single TPO, *inside* the profile: a run that reaches the session high or
    low is a tail, not a single print, and is skipped."""
    c = t.counts
    zones, i, n = [], 0, c.size
    while i < n:
        if c[i] != 1:
            i += 1
            continue
        j = i
        while j + 1 < n and c[j + 1] == 1:
            j += 1
        if j - i + 1 >= min_bins and i > 0 and j < n - 1:
            zones.append(((t.lo_bin + i) * t.bin_size, (t.lo_bin + j + 1) * t.bin_size))
        i = j + 1
    return zones
