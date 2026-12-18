"""Trade memory: look up the most similar past trades before taking a new one.

The idea (Jesse Rutkowski's TikTok, Dec 2026): an AI trader stores every past
trade as a vector ("embedding") of what the market looked like, and before a
new trade it pulls up the closest past situations to see how they turned out.
The trading version of that is a k-nearest-neighbour filter:

    x_i      = feature vector of trade i, built from bars before its entry
    N_k(i)   = the k past trades j with the smallest |x_i - x_j|, among trades
               whose exit time stamp is strictly earlier than trade i's entry
               (bars are close-labelled, so a trade stopped out on its own
               entry bar has exit == entry and must not count as known)
    score_i  = mean R of the trades in N_k(i)
    take trade i  if  score_i > threshold

Features are z-scored with the mean and standard deviation of the trades
before i only, so nothing from the future leaks into the distance. Until the
memory holds ``warmup`` closed trades every trade is taken, and every variant
(and baseline) is scored only on trades after that point.

Baselines that must lose if similarity carries information:

* ``random_take``: skip trades at random with the same take rate.
* ``shuffled``: the same neighbour search, but past outcomes are shuffled
  among the past trades, so the memory "remembers" the wrong results.
* ``recent``: no similarity at all; take the trade if the last k trades
  averaged more than the threshold (an equity-curve filter).
"""

from __future__ import annotations

from typing import Optional

import numpy as np


def _z(past: np.ndarray, x: np.ndarray) -> tuple:
    mu = past.mean(axis=0)
    sd = past.std(axis=0)
    sd[sd == 0] = 1.0
    return (past - mu) / sd, (x - mu) / sd


def knn_scores(X: np.ndarray, r: np.ndarray, entry: np.ndarray, exit_: np.ndarray, k: int,
               warmup: int = 200, rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Mean R of the k nearest closed past trades, for each trade (NaN in the warm-up).

    ``entry``/``exit_`` are comparable time stamps (e.g. int64 ns). Trades must
    be sorted by entry. With ``rng``, outcomes are shuffled among the known
    past trades before averaging (the shuffled-memory baseline).
    """
    n = len(r)
    out = np.full(n, np.nan)
    order = np.argsort(exit_, kind="stable")
    exits_sorted = exit_[order]
    for i in range(n):
        known = order[:np.searchsorted(exits_sorted, entry[i], side="left")]
        if len(known) < max(warmup, k):
            continue
        P, x = _z(X[known], X[i])
        d = ((P - x) ** 2).sum(axis=1)
        nn = np.argpartition(d, k - 1)[:k]
        rk = r[known]
        if rng is not None:
            rk = rk[rng.permutation(len(rk))]
        out[i] = rk[nn].mean()
    return out


def recent_scores(r: np.ndarray, entry: np.ndarray, exit_: np.ndarray, k: int, warmup: int = 200) -> np.ndarray:
    """Mean R of the last k trades that had closed before each entry."""
    n = len(r)
    out = np.full(n, np.nan)
    order = np.argsort(exit_, kind="stable")
    exits_sorted = exit_[order]
    for i in range(n):
        m = np.searchsorted(exits_sorted, entry[i], side="left")
        if m < max(warmup, k):
            continue
        out[i] = r[order[m - k:m]].mean()
    return out


def random_take(scored: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    """Take each scored trade with probability ``rate`` (warm-up trades: False)."""
    return scored & (rng.random(len(scored)) < rate)
