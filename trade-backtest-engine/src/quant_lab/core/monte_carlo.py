"""Monte Carlo robustness checks on a strategy's trade list.

Two different questions, two different resampling schemes:

* **How bad could the drawdown have been?** Reshuffle (permute) the trade
  P&Ls. Every reshuffle uses exactly the same trades, so the final equity is
  identical in every run; only the *path*, and therefore the drawdown,
  changes.
* **How likely is the strategy to lose money?** Bootstrap: draw the same
  number of trades *with replacement*. Some trades appear twice, some not at
  all, so the total varies, and the share of runs that end below the start is
  a meaningful probability of loss. (Under pure reshuffling that number could
  only ever be exactly 0 or 1.)

A strategy passes only if both hold: the 95th-percentile reshuffled drawdown
is within ``max_dd_limit`` *and* the bootstrapped probability of loss is at
most ``max_prob_loss``. A losing strategy with shallow drawdowns no longer
passes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np


@dataclass(frozen=True)
class MonteCarloReport:
    runs: int
    drawdown_p50: float        # reshuffled paths, % of running peak
    drawdown_p95: float
    drawdown_max: float
    final_equity_p5: float     # bootstrapped totals
    final_equity_p50: float
    prob_loss: float           # bootstrapped share of runs ending below starting equity
    max_dd_limit: Optional[float]
    max_prob_loss: Optional[float] = 0.25

    @property
    def drawdown_passed(self) -> Optional[bool]:
        return None if self.max_dd_limit is None else self.drawdown_p95 <= self.max_dd_limit

    @property
    def profit_passed(self) -> Optional[bool]:
        return None if self.max_prob_loss is None else self.prob_loss <= self.max_prob_loss

    @property
    def passed(self) -> Optional[bool]:
        checks = [c for c in (self.drawdown_passed, self.profit_passed) if c is not None]
        return None if not checks else all(checks)


def _max_drawdowns(sims: np.ndarray, initial_equity: float) -> np.ndarray:
    runs = sims.shape[0]
    curves = np.hstack([np.full((runs, 1), initial_equity), initial_equity + np.cumsum(sims, axis=1)])
    peaks = np.maximum.accumulate(curves, axis=1)
    return np.where(peaks > 0, (peaks - curves) / peaks, 1.0).max(axis=1) * 100


def reshuffle(
    trade_pnls: Sequence[float],
    initial_equity: float,
    runs: int = 1_000,
    max_dd_limit: Optional[float] = 20.0,
    max_prob_loss: Optional[float] = 0.25,
    bootstrap: bool = False,
    seed: Optional[int] = 42,
) -> MonteCarloReport:
    """Drawdown distribution from ``runs`` reshuffles (or bootstrap samples if
    ``bootstrap``) plus final-equity distribution and probability of loss
    from ``runs`` bootstrap samples."""
    pnl = np.asarray(trade_pnls, dtype=float)
    if pnl.size == 0:
        return MonteCarloReport(runs, 0.0, 0.0, 0.0, initial_equity, initial_equity, 0.0,
                                max_dd_limit, max_prob_loss)
    rng = np.random.default_rng(seed)
    boot = rng.choice(pnl, size=(runs, pnl.size), replace=True)
    paths = boot if bootstrap else np.array([rng.permutation(pnl) for _ in range(runs)])
    dd = _max_drawdowns(paths, initial_equity)
    final = initial_equity + boot.sum(axis=1)
    return MonteCarloReport(
        runs=runs,
        drawdown_p50=float(np.percentile(dd, 50)),
        drawdown_p95=float(np.percentile(dd, 95)),
        drawdown_max=float(dd.max()),
        final_equity_p5=float(np.percentile(final, 5)),
        final_equity_p50=float(np.percentile(final, 50)),
        prob_loss=float((final < initial_equity).mean()),
        max_dd_limit=max_dd_limit,
        max_prob_loss=max_prob_loss,
    )
