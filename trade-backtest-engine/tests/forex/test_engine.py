from dataclasses import replace
from datetime import date, datetime, timedelta, timezone

import pytest

from quant_lab.core import Backtester, BacktestConfig, Bar, Signal, SignalAction
from quant_lab.core.types import OrderType, Position, Side
from quant_lab.forex.config import get_pair
from quant_lab.forex.engine import ForexExecutionModel, rollovers_between

UTC = timezone.utc
EUR = get_pair("EUR_USD")   # paper default: 1.6 pip spread, 3x at rollover


def mid_bar(ts, o, h, l, c):
    return Bar(ts=ts, open=o, high=h, low=l, close=c, symbol="EUR_USD")


def test_modeled_spread_and_rollover_widening():
    m = ForexExecutionModel(EUR)
    day = mid_bar(datetime(2026, 3, 2, 14, 0, tzinfo=UTC), 1.1, 1.1, 1.1, 1.1)
    roll = mid_bar(datetime(2026, 3, 2, 21, 30, tzinfo=UTC), 1.1, 1.1, 1.1, 1.1)
    assert m.half_spread(day) == pytest.approx(0.00008)
    assert m.half_spread(roll) == pytest.approx(0.00024)
    assert m.quote_bar(+1, day).open == pytest.approx(1.10008)   # ask
    assert m.quote_bar(-1, day).open == pytest.approx(1.09992)   # bid


def test_real_quotes_are_used():
    m = ForexExecutionModel(EUR)
    b = Bar(ts=datetime(2026, 3, 2, 14, 0, tzinfo=UTC), open=1.1, high=1.1, low=1.1, close=1.1,
            bid_open=1.0999, bid_high=1.1001, bid_low=1.0998, bid_close=1.0999,
            ask_open=1.1001, ask_high=1.1003, ask_low=1.1000, ask_close=1.1001)
    assert m.quote_bar(+1, b).high == 1.1003 and m.quote_bar(-1, b).low == 1.0998
    assert m.half_spread(b) == pytest.approx(0.0001)


def test_long_fills_on_ask_exits_on_bid_and_spread_is_reported():
    m = ForexExecutionModel(EUR)
    t0 = datetime(2026, 3, 2, 14, 0, tzinfo=UTC)
    bars = [mid_bar(t0 + timedelta(minutes=15 * i), 1.1, 1.1001, 1.0999, 1.1) for i in range(4)]

    class Plan:
        name, params = "plan", {}
        max_history = None
        def reset(self): pass
        def on_bar(self, bar, state):
            if state.bar_index == 0:
                return Signal(SignalAction.ENTER_LONG, stop_loss=1.0950)
            if state.bar_index == 1:
                return Signal(SignalAction.EXIT)
            return Signal.hold()

    res = Backtester(Plan(), m, BacktestConfig(initial_equity=100_000, risk_per_trade=0.01)).run(bars)
    t = res.trades[0]
    assert t.entry_price == pytest.approx(1.10008) and t.exit_price == pytest.approx(1.09992)
    # Round trip on unchanged mid costs exactly one full spread: 1.6 pips * $10 per 100k
    assert t.gross_pnl == pytest.approx(-t.qty * 0.00016)
    assert t.slippage == pytest.approx(t.qty * 0.00016)


def test_short_stop_triggers_on_ask():
    m = ForexExecutionModel(EUR)
    t0 = datetime(2026, 3, 2, 14, 0, tzinfo=UTC)
    # mid high 1.10195 never reaches the 1.1020 stop, but the ask (mid + 0.8 pip) does
    bars = [mid_bar(t0, 1.1, 1.1, 1.1, 1.1),
            mid_bar(t0 + timedelta(minutes=15), 1.1, 1.1001, 1.0999, 1.1),
            mid_bar(t0 + timedelta(minutes=30), 1.1, 1.10195, 1.0999, 1.1)]

    class Plan:
        name, params, max_history = "plan", {}, None
        def reset(self): pass
        def on_bar(self, bar, state):
            return Signal(SignalAction.ENTER_SHORT, stop_loss=1.1020) if state.bar_index == 0 else Signal.hold()

    res = Backtester(Plan(), m, BacktestConfig()).run(bars)
    assert res.trades[0].exit_reason == "stop"


def test_rollovers_and_triple_wednesday_swap():
    # Tue 2026-03-03 12:00 UTC -> Thu 2026-03-05 12:00 UTC crosses Tue and Wed 17:00 ET
    a, b = datetime(2026, 3, 3, 12, tzinfo=UTC), datetime(2026, 3, 5, 12, tzinfo=UTC)
    assert rollovers_between(a, b) == [date(2026, 3, 3), date(2026, 3, 4)]
    m = ForexExecutionModel(EUR)
    held = Position(side=Side.LONG, quantity=100_000, entry_price=1.1)
    amt = m.carry(held, mid_bar(a, 1.1, 1.1, 1.1, 1.1), mid_bar(b, 1.1, 1.1, 1.1, 1.1))
    assert amt == pytest.approx(-8.83 * (1 + 3))     # Tue 1 night + Wed 3 nights
    short = Position(side=Side.SHORT, quantity=100_000, entry_price=1.1)
    assert m.carry(short, mid_bar(a, 1.1, 1.1, 1.1, 1.1), mid_bar(b, 1.1, 1.1, 1.1, 1.1)) == pytest.approx(2.33 * 4)
    # Saturday / Sunday have no rollover
    sat, mon = datetime(2026, 3, 7, 12, tzinfo=UTC), datetime(2026, 3, 9, 12, tzinfo=UTC)
    assert rollovers_between(sat, mon) == []


def test_sizing_usd_jpy_and_margin_cap():
    jpy = get_pair("USD_JPY")
    m = ForexExecutionModel(jpy)
    b = mid_bar(datetime(2026, 3, 2, 14, tzinfo=UTC), 150, 150, 150, 150)
    # $10k * 1% = $100; 20 pips * (0.01/150) $/unit -> 75,000 units
    assert m.size(10_000, 1, 150.0, 149.8, 0.01, b) == 75_000
    # A 2-pip stop wants 750k units but 2% margin on $10k caps at 500k USD notional
    assert m.size(10_000, 1, 150.0, 149.98, 0.01, b) == 500_000


def test_cross_needs_conversion_rate():
    ej = get_pair("EUR_JPY")
    m = ForexExecutionModel(ej, rates={"USD_JPY": 150.0, "EUR_USD": 1.08})
    b = mid_bar(datetime(2026, 3, 2, 14, tzinfo=UTC), 162, 162, 162, 162)
    assert m.pnl(162.0, 163.0, 10_000, 1, b) == pytest.approx(10_000 / 150.0)
    assert m.size(10_000, 1, 162.0, 161.8, 0.01, b) > 0


def test_entry_blocks():
    news = (datetime(2026, 3, 6, 13, 0, tzinfo=UTC), datetime(2026, 3, 6, 14, 0, tzinfo=UTC))
    m = ForexExecutionModel(EUR, news_windows=[news])
    assert not m.entry_allowed(mid_bar(datetime(2026, 3, 2, 22, 0, tzinfo=UTC), 1, 1, 1, 1))
    assert not m.entry_allowed(mid_bar(datetime(2026, 3, 6, 13, 30, tzinfo=UTC), 1, 1, 1, 1))
    assert m.entry_allowed(mid_bar(datetime(2026, 3, 6, 15, 0, tzinfo=UTC), 1, 1, 1, 1))


def test_commission_profile():
    core = replace(EUR, commission_per_10k_per_side=0.5)
    assert ForexExecutionModel(core).fees(100_000, 1.1, None) == pytest.approx(5.0)


def test_carry_reaches_tear_sheet_when_a_trade_holds_over_rollover():
    """End to end: a long held through Wednesday's 17:00 New York rollover
    pays three nights of swap, and the tear sheet's Total Carry shows it.
    (The M3 strategies all exit before 22:00 UTC, which is why their carry
    is 0, not because swaps are switched off.)"""
    from quant_lab.core.metrics import tear_sheet
    from quant_lab.forex.engine import run_backtest
    from tests.core.helpers import Script

    t0 = datetime(2026, 3, 4, 18, 0, tzinfo=UTC)          # Wednesday, 13:00 New York
    bars = [mid_bar(t0 + timedelta(hours=i), 1.1, 1.1005, 1.0995, 1.1) for i in range(1, 9)]
    plan = {0: Signal(SignalAction.ENTER_LONG, stop_loss=1.09, take_profit=1.12),
            6: Signal(SignalAction.EXIT)}
    res = run_backtest(Script(plan=plan), bars, EUR)
    assert len(res.trades) == 1
    t = res.trades[0]
    assert rollovers_between(t.entry_ts, t.exit_ts)       # crossed 22:00 UTC
    expected = EUR.swap_amount(Side.LONG, t.qty, date(2026, 3, 4))
    assert expected < 0                                    # EUR_USD long pays swap
    assert t.carry == pytest.approx(expected)
    assert tear_sheet(res)["Total Carry"] == pytest.approx(expected)


def test_strategies_flat_before_rollover_pay_no_carry():
    from quant_lab.core.metrics import tear_sheet
    from quant_lab.forex.engine import run_backtest
    from tests.core.helpers import Script

    t0 = datetime(2026, 3, 4, 14, 0, tzinfo=UTC)
    bars = [mid_bar(t0 + timedelta(hours=i), 1.1, 1.1005, 1.0995, 1.1) for i in range(1, 6)]
    plan = {0: Signal(SignalAction.ENTER_LONG, stop_loss=1.09, take_profit=1.12),
            3: Signal(SignalAction.EXIT)}
    assert tear_sheet(run_backtest(Script(plan=plan), bars, EUR))["Total Carry"] == 0.0
