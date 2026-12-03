"""Session volume profile built from 1-minute OHLCV bars.

A volume profile answers "how much traded at each price?" rather than "how
much traded in each minute?". With only 1-minute bars we do not know where
inside a bar's high-low range its volume traded, so each bar's volume is
spread evenly over the price bins it touched. That is the standard
approximation charting platforms use when tick data is not loaded; the lab
checks it against real tick data where we have some.

Terms (see the theory chapter for pictures):

* POC (point of control): the price bin with the most volume.
* Value area: the smallest band around the POC holding 70% of the volume.
* HVN / LVN: high / low volume nodes, the peaks and valleys of the profile.
  A "ledge" is an LVN: the thin spot between two high-volume shelves where
  price moved fast and little business was done.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np
import pandas as pd

NY = "America/New_York"


def session_dates(index: pd.DatetimeIndex) -> np.ndarray:
    """CME trade date for each timestamp: a session runs 18:00 to 17:00 New
    York time and is named after the day it ends (Sunday 18:00 -> Monday)."""
    ny = index.tz_convert(NY)
    return (ny + pd.Timedelta(hours=6)).normalize().tz_localize(None).values.astype("datetime64[D]")


@dataclass
class Profile:
    bin_size: float
    lo_bin: int                    # integer index of the first bin
    volume: np.ndarray             # volume per bin (raw)
    smooth: np.ndarray = field(default=None)  # smoothed volume per bin

    @property
    def prices(self) -> np.ndarray:
        """Centre price of every bin."""
        return (self.lo_bin + np.arange(self.volume.size) + 0.5) * self.bin_size

    @property
    def poc(self) -> float:
        return float(self.prices[int(np.argmax(self.volume))])

    def value_area(self, share: float = 0.70) -> tuple[float, float]:
        """(VAL, VAH): grow outward from the POC, adding the larger neighbour
        each step, until ``share`` of the volume is inside."""
        v = self.volume
        i = j = int(np.argmax(v))
        total, inside = v.sum(), v[i]
        while inside < share * total and (i > 0 or j < v.size - 1):
            up = v[j + 1] if j + 1 < v.size else -1.0
            dn = v[i - 1] if i > 0 else -1.0
            if up >= dn:
                j += 1
                inside += up
            else:
                i -= 1
                inside += dn
        p = self.prices
        return float(p[i] - self.bin_size / 2), float(p[j] + self.bin_size / 2)


def _gauss(values: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return values.astype(float)
    r = int(np.ceil(3 * sigma))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
    k /= k.sum()
    padded = np.pad(values.astype(float), r, mode="edge")
    return np.convolve(padded, k, mode="valid")


def build_profile(high: np.ndarray, low: np.ndarray, volume: np.ndarray,
                  bin_size: float, smooth_sigma: float = 2.0) -> Profile:
    """Volume per price bin; each bar's volume is split evenly over the bins
    between its low and high (inclusive)."""
    high = np.asarray(high, float)
    low = np.asarray(low, float)
    vol = np.asarray(volume, float)
    if high.size == 0:
        return Profile(bin_size, 0, np.zeros(1), np.zeros(1))
    lo_b = np.floor(low / bin_size + 1e-9).astype(np.int64)
    hi_b = np.floor(high / bin_size - 1e-9).astype(np.int64)
    hi_b = np.maximum(hi_b, lo_b)
    n = hi_b - lo_b + 1
    base = int(lo_b.min())
    out = np.zeros(int(hi_b.max()) - base + 1)
    idx = np.repeat(lo_b - base, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
    np.add.at(out, idx, np.repeat(vol / n, n))
    return Profile(bin_size, base, out, _gauss(out, smooth_sigma))


def profile_from_ticks(price: np.ndarray, size: np.ndarray, bin_size: float,
                       smooth_sigma: float = 2.0) -> Profile:
    """Exact profile from trades (used only to check the 1-minute approximation)."""
    b = np.floor(np.asarray(price, float) / bin_size + 1e-9).astype(np.int64)
    base = int(b.min())
    out = np.bincount(b - base, weights=np.asarray(size, float))
    return Profile(bin_size, base, out, _gauss(out, smooth_sigma))


def find_lvns(p: Profile, depth: float = 0.5, window: int = 15, edge: int = 3,
              merge: int = 3) -> List[float]:
    """Low volume nodes: local minima of the smoothed profile that are deep
    valleys between two higher shelves.

    A bin ``i`` is an LVN when it is a local minimum and
    ``smooth[i] <= depth * min(peak_left, peak_right)``, where the peaks are
    the highest smoothed volume within ``window`` bins on each side. Minima
    within ``edge`` bins of the profile's ends are ignored (thin tails are not
    ledges), and LVNs within ``merge`` bins of each other keep only the
    deepest. Returns bin-centre prices, low to high.
    """
    s = p.smooth
    n = s.size
    cands = []
    for i in range(max(edge, 1), n - max(edge, 1)):
        if not (s[i] <= s[i - 1] and s[i] <= s[i + 1] and (s[i] < s[i - 1] or s[i] < s[i + 1])):
            continue
        left = s[max(0, i - window):i].max()
        right = s[i + 1:i + 1 + window].max()
        shelf = min(left, right)
        if shelf > 0 and s[i] <= depth * shelf:
            cands.append((i, s[i] / shelf))
    kept: List[tuple] = []
    for i, ratio in cands:
        if kept and i - kept[-1][0] <= merge:
            if ratio < kept[-1][1]:
                kept[-1] = (i, ratio)
            continue
        kept.append((i, ratio))
    prices = p.prices
    return [float(prices[i]) for i, _ in kept]
