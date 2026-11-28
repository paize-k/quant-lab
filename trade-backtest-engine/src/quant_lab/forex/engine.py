"""Spot FX friction model and backtest entry point.

``ForexExecutionModel`` plugs spot FX mechanics into the shared
``core.engine.Backtester``:

* **Bid/ask execution.** Buys fill on the ask, sells on the bid. With real
  bid/ask candles the engine uses them directly; with mid-only data it
  models the spread from the pair's cost profile, widened by
  ``rollover_spread_multiplier`` in the 21:00-23:00 UTC rollover window.
  Long stops and targets therefore trigger on the *bid*, short ones on the
  *ask*.
* **Pip value in account currency.** P&L in the quote currency is converted
  to the account currency (USD/JPY divides by the price; crosses such as
  EUR/JPY need a ``rates`` entry like ``{"USD_JPY": 150.0}``).
* **Sizing.** units = floor(equity * risk / (stop pips * pip value per
  unit)), rounded to the lot step and capped by margin
  (units * base value * margin rate <= equity).
* **Swaps.** Each New York 17:00 rollover a position is held through books
  the profile's swap, three nights' worth on Wednesday.
* **Entry blocks.** No new entries during the rollover window or listed
  news windows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, time, timedelta
from typing import Mapping, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

from quant_lab.core.engine import BacktestConfig, BacktestResult, Backtester, Quote, ScaleOutRule
from quant_lab.core.strategy import BaseStrategy
from quant_lab.core.types import Bar, OrderType, Position
from quant_lab.forex.config.pairs import ForexPairSpec
from quant_lab.forex.config.risk import ForexRiskLimits
from quant_lab.forex.config.sessions import is_rollover_window

NEW_YORK = ZoneInfo("America/New_York")
ROLLOVER_TIME_NY = time(17, 0)

NewsWindow = Tuple[datetime, datetime]


def rollovers_between(start: datetime, end: datetime) -> list:
    """New York dates whose 17:00 ET rollover falls in ``(start, end]``
    (weekdays only)."""
    out = []
    d = start.astimezone(NEW_YORK).date()
    last = end.astimezone(NEW_YORK).date()
    while d <= last:
        t = datetime.combine(d, ROLLOVER_TIME_NY, tzinfo=NEW_YORK)
        if start < t <= end and d.weekday() < 5:
            out.append(d)
        d += timedelta(days=1)
    return out


@dataclass
class ForexExecutionModel:
    pair: ForexPairSpec
    account_currency: str = "USD"
    rates: Optional[Mapping[str, float]] = None
    slippage_pips: float = 0.0              # extra on market/stop fills, on top of the spread
    block_rollover_entries: bool = True
    news_windows: Sequence[NewsWindow] = ()
    margin_buffer: float = 1.0
    max_units: Optional[float] = None
    swaps_booked: float = field(default=0.0, init=False)

    # ---- spread / quotes -------------------------------------------------
    def half_spread(self, bar: Bar) -> float:
        if bar.has_quotes:
            return max(bar.ask_close - bar.bid_close, 0.0) / 2  # type: ignore[operator]
        pips = self.pair.spread_pips(in_rollover=is_rollover_window(bar.ts))
        return self.pair.pips_to_price(pips) / 2

    def quote_bar(self, side: int, bar: Bar) -> Quote:
        if bar.has_quotes:
            if side > 0:
                return Quote(bar.ask_open, bar.ask_high, bar.ask_low, bar.ask_close)  # type: ignore[arg-type]
            return Quote(bar.bid_open, bar.bid_high, bar.bid_low, bar.bid_close)  # type: ignore[arg-type]
        h = self.half_spread(bar) * (1 if side > 0 else -1)
        return Quote(bar.open + h, bar.high + h, bar.low + h, bar.close + h)

    # ---- sessions / blocks ----------------------------------------------
    def in_news_window(self, ts: datetime) -> bool:
        return any(a <= ts <= b for a, b in self.news_windows)

    def entry_allowed(self, bar: Bar) -> bool:
        if self.block_rollover_entries and is_rollover_window(bar.ts):
            return False
        return not self.in_news_window(bar.ts)

    def must_flatten(self, bar: Bar) -> bool:
        return False  # FX trades 24h; strategies decide time exits themselves

    # ---- prices, costs, sizing ------------------------------------------
    def fill_price(self, side: int, price: float, bar: Bar, order_type: OrderType) -> float:
        if order_type is OrderType.LIMIT:
            return self.pair.round_price(price)
        return self.pair.round_price(price + side * self.pair.pips_to_price(self.slippage_pips))

    def fees(self, qty: float, price: float, bar: Bar) -> float:
        return self.pair.commission(qty, sides=1)

    def pnl(self, entry_price: float, exit_price: float, qty: float, side: int, bar: Bar) -> float:
        return self.pair.pnl(entry_price, exit_price, qty, side, self.account_currency, self.rates)

    def round_quantity(self, qty: float) -> float:
        return self.pair.round_units(qty)

    def size(self, equity: float, side: int, entry_price: float, stop_price: float,
             risk_fraction: float, bar: Bar) -> float:
        stop_pips = abs(entry_price - stop_price) / self.pair.pip_size
        if stop_pips <= 0:
            return 0.0
        units = self.pair.units_for_risk(equity, risk_fraction, stop_pips, self.account_currency,
                                         entry_price, self.rates)
        per_unit_margin = self.pair.margin_required(1.0, self.account_currency, entry_price, self.rates)
        if per_unit_margin > 0:
            units = min(units, self.pair.round_units(equity * self.margin_buffer / per_unit_margin))
        if self.max_units is not None:
            units = min(units, self.max_units)
        return units

    # ---- swaps -----------------------------------------------------------
    def carry(self, position: Position, prev_bar: Bar, bar: Bar) -> float:
        if position.is_flat:
            return 0.0
        amt = sum(self.pair.swap_amount(int(position.side), position.quantity, d)
                  for d in rollovers_between(prev_bar.ts, bar.ts))
        self.swaps_booked += amt
        return amt


def run_backtest(
    strategy: BaseStrategy,
    bars: Sequence[Bar],
    pair: ForexPairSpec,
    initial_equity: float = 100_000.0,
    limits: Optional[ForexRiskLimits] = None,
    rates: Optional[Mapping[str, float]] = None,
    news_windows: Sequence[NewsWindow] = (),
    slippage_pips: float = 0.0,
    scale_out: bool = False,
) -> BacktestResult:
    """Run ``strategy`` on FX ``bars`` with ``pair``'s spread, swaps and sizing.

    Risk per trade and the daily-loss / loss-streak breakers come from
    ``limits`` (``ForexRiskLimits()`` by default). The daily-loss breaker
    resets on each New York calendar day.
    """
    limits = limits or ForexRiskLimits()
    model = ForexExecutionModel(pair, account_currency=pair.account_currency, rates=rates,
                                slippage_pips=slippage_pips,
                                block_rollover_entries=limits.block_rollover_entries,
                                news_windows=news_windows)
    cfg = BacktestConfig(
        initial_equity=initial_equity,
        risk_per_trade=limits.risk_per_trade,
        max_daily_loss=limits.max_daily_loss,
        max_consecutive_losses=limits.max_consecutive_losses,
        scale_out=ScaleOutRule(1.5, 0.5, 0.0) if scale_out else None,
        day_key_tz="America/New_York",
    )
    return Backtester(strategy, model, cfg).run(bars)
