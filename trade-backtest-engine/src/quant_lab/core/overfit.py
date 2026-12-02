"""Overfitting diagnostics: deflated Sharpe ratio and probability of backtest
overfitting (PBO).

Trying many settings and keeping the best one inflates its Sharpe: some
settings look good by luck. These two tools put a number on that.

* ``deflated_sharpe`` (Bailey & Lopez de Prado, 2014). The best of ``n``
  trials is compared with the Sharpe you would expect from the *luckiest* of
  ``n`` strategies that have no edge at all, adjusting for sample length,
  skew and fat tails. The result is a probability: 0.95+ means the Sharpe is
  very unlikely to be luck; below ~0.5 means it is about what luck delivers.

* ``pbo`` (Bailey, Borwein, Lopez de Prado & Zhu, 2017, "CSCV"). The return
  history of every setting is cut into ``n_splits`` blocks. For every way of
  picking half the blocks as "in-sample", find the best setting there and see
  where it ranks on the other half. PBO is the share of splits where the
  in-sample winner lands in the *bottom half* out of sample. 0 is good, 0.5 is
  a coin flip, above 0.5 means picking the best backtest is worse than random.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from statistics import NormalDist
from typing import Sequence

import numpy as np
import pandas as pd

_N = NormalDist()
EULER_GAMMA = 0.5772156649015329


def expected_max_sharpe(n_trials: int, sharpe_var: float) -> float:
    """Expected maximum per-period Sharpe among ``n_trials`` zero-edge trials
    whose Sharpe estimates have variance ``sharpe_var``."""
    if n_trials < 2 or sharpe_var <= 0:
        return 0.0
    g = EULER_GAMMA
    return math.sqrt(sharpe_var) * ((1 - g) * _N.inv_cdf(1 - 1 / n_trials)
                                    + g * _N.inv_cdf(1 - 1 / (n_trials * math.e)))


def probabilistic_sharpe(returns: Sequence[float], benchmark: float = 0.0) -> float:
    """P(true per-period Sharpe > ``benchmark``) given the sample's length,
    skew and kurtosis (PSR)."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    t = r.size
    if t < 3 or r.std(ddof=1) == 0:
        return float("nan")
    sr = r.mean() / r.std(ddof=1)
    z = (r - r.mean()) / r.std(ddof=0)
    skew, kurt = float((z ** 3).mean()), float((z ** 4).mean())
    denom = 1 - skew * sr + (kurt - 1) / 4 * sr ** 2
    if denom <= 0:
        return float("nan")
    return _N.cdf((sr - benchmark) * math.sqrt(t - 1) / math.sqrt(denom))


@dataclass(frozen=True)
class DeflatedSharpe:
    sharpe: float            # per-period Sharpe of the chosen strategy
    luck_benchmark: float    # expected best per-period Sharpe from n_trials of pure luck
    n_trials: int
    probability: float       # the deflated Sharpe ratio: P(edge is real)


def deflated_sharpe(best_returns: Sequence[float], trial_sharpes: Sequence[float]) -> DeflatedSharpe:
    """``best_returns``: per-period returns of the setting you picked.
    ``trial_sharpes``: per-period Sharpe of *every* setting you tried
    (including the picked one), same frequency."""
    s = np.asarray([x for x in trial_sharpes if np.isfinite(x)], dtype=float)
    n = max(int(s.size), 1)
    bench = expected_max_sharpe(n, float(s.var(ddof=1)) if s.size > 1 else 0.0)
    r = np.asarray(best_returns, dtype=float)
    sr = float(r.mean() / r.std(ddof=1)) if r.size > 1 and r.std(ddof=1) > 0 else float("nan")
    return DeflatedSharpe(sr, bench, n, probabilistic_sharpe(r, bench))


def pbo(returns: pd.DataFrame, n_splits: int = 10) -> float:
    """Probability of backtest overfitting by combinatorially symmetric
    cross-validation. ``returns``: one column per setting, one row per period
    (e.g. daily P&L / equity). Needs at least 2 columns."""
    m = returns.dropna(how="all").fillna(0.0).to_numpy(dtype=float)
    t, n = m.shape
    if n < 2:
        return float("nan")
    n_splits -= n_splits % 2
    if n_splits < 2 or t < 2 * n_splits:
        return float("nan")
    blocks = np.array_split(np.arange(t), n_splits)

    def sharpe(rows: np.ndarray) -> np.ndarray:
        sub = m[rows]
        sd = sub.std(axis=0, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(sd > 0, sub.mean(axis=0) / sd, -np.inf)

    logits = []
    for ins in combinations(range(n_splits), n_splits // 2):
        is_rows = np.concatenate([blocks[i] for i in ins])
        oos_rows = np.concatenate([blocks[i] for i in range(n_splits) if i not in ins])
        best = int(np.argmax(sharpe(is_rows)))
        oos = sharpe(oos_rows)
        rank = (oos < oos[best]).sum() + 0.5 * ((oos == oos[best]).sum() - 1) + 1  # 1..n, ties averaged
        w = rank / (n + 1)
        logits.append(math.log(w / (1 - w)))
    return float(np.mean(np.asarray(logits) <= 0))
