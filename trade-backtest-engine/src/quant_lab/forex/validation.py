"""Forex validation suite: comparative tear sheet, walk-forward optimisation
and 1,000-run Monte Carlo for every strategy.

    from quant_lab.forex.config import get_pair
    from quant_lab.forex.validation import validate
    report = validate(bars, get_pair("EUR_USD"))
    print(report.tear_sheets)
    print(report.robustness)

Run ``python -m quant_lab.forex.validation`` for a demo on synthetic data.
"""

from __future__ import annotations

import warnings as _warnings
from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Type

import pandas as pd

from quant_lab.core.engine import BacktestResult
from quant_lab.core.metrics import compare, sample_warning
from quant_lab.core.monte_carlo import MonteCarloReport, reshuffle
from quant_lab.core.strategy import BaseStrategy
from quant_lab.core.types import Bar
from quant_lab.core.wfo import WalkForwardReport, walk_forward
from quant_lab.forex.config.pairs import ForexPairSpec
from quant_lab.forex.config.risk import ForexRiskLimits
from quant_lab.forex.engine import NewsWindow, run_backtest
from quant_lab.forex.strategies import (
    AsianRangeReversion, ForexHybrid, LondonNYBreakout, MTFTrendPullback,
)

DEFAULT_STRATEGIES: Dict[str, Type[BaseStrategy]] = {
    "London/NY Breakout": LondonNYBreakout,
    "MTF Trend Pullback": MTFTrendPullback,
    "Asian Range Reversion": AsianRangeReversion,
    "Hybrid": ForexHybrid,
}

DEFAULT_SPACES: Dict[str, Dict[str, Sequence]] = {
    "London/NY Breakout": {"compression_ratio": [0.7, 1.0], "target_r": [1.5, 2.5]},
    "MTF Trend Pullback": {"adx_min": [18.0, 25.0], "atr_stop": [1.0, 2.0]},
    "Asian Range Reversion": {"range_hours": [2, 3], "max_range_pips": [20.0, 35.0]},
    "Hybrid": {"adx_trend": [20.0, 26.0], "atr_pct_low": [0.4, 0.6]},
}


@dataclass
class ValidationReport:
    results: Dict[str, BacktestResult]
    tear_sheets: pd.DataFrame
    wfo: Dict[str, WalkForwardReport] = field(default_factory=dict)
    monte_carlo: Dict[str, MonteCarloReport] = field(default_factory=dict)

    @property
    def warnings(self) -> List[str]:
        """Plain-English sample-size warnings: read these before the numbers."""
        out: List[str] = []
        for name, res in self.results.items():
            msg = sample_warning(len(res.trades), f"{name} (full sample)")
            if msg:
                out.append(msg)
            if name in self.wfo:
                out += [f"{name} WFO {w}" for w in self.wfo[name].warnings]
        return out

    @property
    def robustness(self) -> pd.DataFrame:
        rows = {}
        for name in self.results:
            w, mc = self.wfo.get(name), self.monte_carlo.get(name)
            rows[name] = {
                "WFO OOS Net PnL": None if w is None else w.summary["Net PnL"],
                "WFO OOS Sharpe": None if w is None else w.summary["Sharpe"],
                "WFO OOS Trades": None if w is None else w.summary["Trades"],
                "MC p50 DD %": None if mc is None else mc.drawdown_p50,
                "MC p95 DD %": None if mc is None else mc.drawdown_p95,
                "MC P(loss) (bootstrap)": None if mc is None else mc.prob_loss,
                "MC DD pass": None if mc is None else mc.drawdown_passed,
                "MC profit pass": None if mc is None else mc.profit_passed,
                "MC pass": None if mc is None else mc.passed,
            }
        return pd.DataFrame(rows)


def validate(
    bars: Sequence[Bar],
    pair: ForexPairSpec,
    strategies: Optional[Mapping[str, BaseStrategy]] = None,
    spaces: Optional[Mapping[str, Mapping[str, Sequence]]] = None,
    initial_equity: float = 100_000.0,
    limits: Optional[ForexRiskLimits] = None,
    rates: Optional[Mapping[str, float]] = None,
    news_windows: Sequence[NewsWindow] = (),
    wfo_folds: int = 4,
    mc_runs: int = 1_000,
    mc_dd_limit: float = 20.0,
    mc_max_prob_loss: float = 0.25,
    run_wfo: bool = True,
) -> ValidationReport:
    bars = list(bars)
    if strategies is None:
        strategies = {}
        for n, c in DEFAULT_STRATEGIES.items():
            strategies[n] = c(pair=pair.symbol) if "pair" in c.default_params else c()
    strategies = dict(strategies)
    spaces = DEFAULT_SPACES if spaces is None else spaces

    def run(strat: BaseStrategy, b: Sequence[Bar], eq: float) -> BacktestResult:
        return run_backtest(strat, b, pair, eq, limits=limits, rates=rates, news_windows=news_windows)

    results = {name: run(s, bars, initial_equity) for name, s in strategies.items()}
    report = ValidationReport(results, compare(results))
    for name, res in results.items():
        report.monte_carlo[name] = reshuffle([t.net_pnl for t in res.trades], initial_equity,
                                             runs=mc_runs, max_dd_limit=mc_dd_limit,
                                             max_prob_loss=mc_max_prob_loss)
        if run_wfo and name in spaces:
            strat = strategies[name]
            fixed = {k: v for k, v in strat.params.items() if k not in spaces[name]}
            report.wfo[name] = walk_forward(type(strat), spaces[name], bars, run, n_folds=wfo_folds,
                                            initial_equity=initial_equity, fixed_params=fixed,
                                            min_trades=3)
    for msg in report.warnings:
        _warnings.warn(msg, stacklevel=2)
    return report


def _demo() -> None:  # pragma: no cover - manual entry point
    from quant_lab.core.data import bars_from_dataframe
    from quant_lab.forex.config import get_pair
    from quant_lab.forex.data import add_modeled_spread
    from quant_lab.forex.data.synthetic import synthetic_fx

    pair = get_pair("EUR_USD")
    df = add_modeled_spread(synthetic_fx(pair, days=120), pair)
    bars = list(bars_from_dataframe(df, symbol=pair.symbol, tz="UTC"))
    rep = validate(bars, pair)
    pd.set_option("display.width", 160)
    print("Synthetic data - checks the plumbing only, says nothing about real edge.\n")
    print(rep.tear_sheets.round(2).to_string())
    print()
    print(rep.robustness.round(2).to_string())
    if rep.warnings:
        print("\nWarnings (read before trusting the numbers):")
        for w in rep.warnings:
            print(" -", w)


if __name__ == "__main__":  # pragma: no cover
    _demo()
