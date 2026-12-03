"""SMT divergence between two correlated markets (e.g. ES and NQ).

"Smart money technique" divergence: when two markets that usually move
together disagree at a swing. If NQ sweeps below its recent low but ES holds
above its own, the sell-off is not confirmed, which ICT-style traders read as
a bullish sign at support (and the mirror image at resistance).

* ``smt``: over a ``lookback`` window, exactly one market takes out the
  extreme of the window before it.
* ``ismt`` ("internal" / two-candle SMT): the same test on two consecutive
  candles: one market makes a lower low (higher high) than its previous
  candle, the other does not.

Both return +1 (bullish), -1 (bearish) or 0 for the bar at position ``i``,
using bars up to and including ``i`` only.
"""

from __future__ import annotations

import numpy as np


def ismt(low_a, high_a, low_b, high_b, i: int) -> int:
    if i < 1:
        return 0
    bull = (low_a[i] < low_a[i - 1]) != (low_b[i] < low_b[i - 1])
    bear = (high_a[i] > high_a[i - 1]) != (high_b[i] > high_b[i - 1])
    if bull and not bear:
        return 1
    if bear and not bull:
        return -1
    return 0


def smt(low_a, high_a, low_b, high_b, i: int, lookback: int = 15, recent: int = 3) -> int:
    """Did exactly one market break the extreme of the ``lookback`` bars
    before the last ``recent`` bars?"""
    s = i - recent + 1          # first bar of the "recent" block
    if s - lookback < 0:
        return 0
    ref = slice(s - lookback, s)
    now = slice(s, i + 1)
    a_ll = np.min(low_a[now]) < np.min(low_a[ref])
    b_ll = np.min(low_b[now]) < np.min(low_b[ref])
    a_hh = np.max(high_a[now]) > np.max(high_a[ref])
    b_hh = np.max(high_b[now]) > np.max(high_b[ref])
    bull, bear = a_ll != b_ll, a_hh != b_hh
    if bull and not bear:
        return 1
    if bear and not bull:
        return -1
    return 0
