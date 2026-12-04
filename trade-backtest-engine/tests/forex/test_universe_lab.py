"""Wider trend universe: new instrument specs, financing, the currency cap
replay, trade attribution and the prop-account check (universe_lab.py)."""

import dataclasses
import sys
from datetime import date, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # the lab scripts live at the repo root

import universe_lab as U  # noqa: E402
from quant_lab.core.data import bars_from_dataframe  # noqa: E402
from quant_lab.forex.config import get_pair  # noqa: E402
from quant_lab.forex.config.costs import PAPER_DEFAULT  # noqa: E402
from quant_lab.forex.config.pairs import INDICES, PAIRS, is_index  # noqa: E402
from quant_lab.forex.data import add_modeled_spread  # noqa: E402
from quant_lab.forex.data.synthetic import synthetic_fx  # noqa: E402
from quant_lab.forex.engine import run_backtest  # noqa: E402
from quant_lab.forex.macro import DxyTrendFilter, PointInTime, RateBook  # noqa: E402

UTC = timezone.utc


def ts(s):
    return pd.Timestamp(s, tz="UTC")


# -------------------------------------------------------------- specs ----
def test_every_universe_instrument_has_a_spec_and_costs():
    for inst in dict.fromkeys(sum(U.UNIVERSES.values(), [])):
        assert inst in PAIRS, inst
        assert get_pair(inst).symbol == inst            # PAPER_DEFAULT has costs for it
    assert set(INDICES) <= set(PAPER_DEFAULT.costs)


def test_new_specs_use_market_conventions():
    assert get_pair("GBP_JPY").pip_size == 0.01 and get_pair("GBP_JPY").price_precision == 3
    assert get_pair("EUR_NZD").pip_size == 0.0001
    spx = get_pair("SPX500_USD")
    assert spx.pip_size == 1.0 and spx.price_precision == 1 and spx.margin_rate == 0.05
    assert is_index("SPX500_USD") and is_index("de30/eur") and not is_index("XAU_USD")


def test_dxy_filter_ignores_indices_but_not_gold():
    up = PointInTime(pd.Series([1.0], index=pd.DatetimeIndex([ts("2020-01-01")])))
    f = DxyTrendFilter(up)
    when = ts("2021-01-01").to_pydatetime()
    assert f.allows("SPX500_USD", +1, when)              # long index = "short USD" only on paper
    assert not f.allows("XAU_USD", +1, when)             # long gold is short USD for real
    assert not f.allows("EUR_USD", +1, when)


def test_rate_book_has_nzd():
    rb = RateBook.bis()
    assert rb.rate("NZD", ts("2023-06-01").to_pydatetime()) is not None


# ---------------------------------------------------------- financing ----
def _book(rates: dict) -> RateBook:
    idx = pd.DatetimeIndex([ts("2020-01-01")])
    return RateBook({c: PointInTime(pd.Series([r], index=idx)) for c, r in rates.items()})


def test_fx_financing_is_rate_differential_minus_admin_fee():
    rb = _book({"AUD": 4.0, "JPY": 0.0, "USD": 5.0})
    when = ts("2023-01-01")
    assert U.financing_rate("AUD_JPY", +1, when, rb) == pytest.approx(4.0 - 1.0)   # long earns carry less 1%
    assert U.financing_rate("AUD_JPY", -1, when, rb) == pytest.approx(-4.0 - 1.0)
    assert U.financing_rate("XAU_USD", +1, when, rb) == pytest.approx(-5.0 - 1.0)  # gold earns nothing


def test_index_financing_is_reference_rate_plus_minus_2_5():
    rb = _book({"USD": 5.0, "EUR": 2.0})
    when = ts("2023-01-01")
    assert U.financing_rate("SPX500_USD", +1, when, rb) == pytest.approx(-7.5)
    assert U.financing_rate("SPX500_USD", -1, when, rb) == pytest.approx(2.5)
    assert U.financing_rate("DE30_EUR", -1, when, rb) == pytest.approx(-0.5)        # short pays when ref < 2.5%


def test_unknown_rates_still_charge_the_admin_fee():
    assert U.financing_rate("EUR_NZD", +1, ts("2023-01-01"), _book({"EUR": 3.0})) == -1.0


def test_triple_night_is_wednesday_for_fx_and_friday_for_indices():
    wed, fri, sat = date(2024, 1, 3), date(2024, 1, 5), date(2024, 1, 6)
    assert U.nights("EUR_USD", wed) == 3 and U.nights("EUR_USD", fri) == 1
    assert U.nights("SPX500_USD", fri) == 3 and U.nights("SPX500_USD", wed) == 1
    assert U.nights("EUR_USD", sat) == 0


# ------------------------------------------------------ currency cap ----
def _rec(inst, side, start, end, risk=0.005):
    t = pd.DatetimeIndex([ts(end)])
    return U.TradeRec(inst, side, ts(start), ts(end), risk, t.tz_convert(None).to_numpy(), np.array([0.001]))


def test_cap_allows_two_same_way_bets_on_a_currency_then_blocks():
    trades = [_rec("EUR_USD", +1, "2024-01-01", "2024-01-10"),      # short USD 0.5%
              _rec("GBP_USD", +1, "2024-01-02", "2024-01-10"),      # short USD 1.0%
              _rec("AUD_USD", +1, "2024-01-03", "2024-01-10"),      # would be 1.5%: blocked
              _rec("USD_JPY", +1, "2024-01-04", "2024-01-10"),      # long USD reduces it: allowed
              _rec("AUD_USD", +1, "2024-01-11", "2024-01-20")]      # after the others closed: allowed
    book = U.through_cap(trades)
    assert book.blocked_by_cap == 1
    assert [t.inst for t in book.taken] == ["EUR_USD", "GBP_USD", "USD_JPY", "AUD_USD"]
    assert len(U.through_cap(trades, cap=None).taken) == 5


def test_cap_counts_crosses_against_both_currencies():
    trades = [_rec("EUR_JPY", +1, "2024-01-01", "2024-01-10"),      # long EUR, short JPY
              _rec("GBP_JPY", +1, "2024-01-02", "2024-01-10"),      # short JPY 1.0%
              _rec("AUD_JPY", +1, "2024-01-03", "2024-01-10")]      # short JPY 1.5%: blocked
    assert U.through_cap(trades).blocked_by_cap == 1


def test_h4_pnl_rescales_every_trade_to_the_same_risk():
    a = _rec("EUR_USD", +1, "2024-01-01", "2024-01-02", risk=0.004)
    s = U.h4_pnl([a], risk=0.008)
    assert s.iloc[0] == pytest.approx(0.002)                       # 0.001 at 0.4% risk -> 0.002 at 0.8%
    assert s.index.tz is not None and s.index[0] == ts("2024-01-02")


# -------------------------------------------------- trade attribution ----
def test_trade_records_add_up_to_each_trade_and_add_financing():
    spec = dataclasses.replace(get_pair("EUR_USD"), swap_long_per_100k=0.0, swap_short_per_100k=0.0)
    df = add_modeled_spread(synthetic_fx(spec, days=400, bar_minutes=240, seed=3), spec)
    bars = list(bars_from_dataframe(df, symbol="EUR_USD", tz="UTC"))
    res = run_backtest(U.DonchianTrend(entry_channel=20, atr_stop=2.0, signal_minutes=240), bars, spec, U.EQ0,
                       rates=U.RATES)
    assert res.trades
    flat = U.trade_records("EUR_USD", res, spec, _book({"EUR": 0.0, "USD": 0.0}))
    for rec, tr in zip(flat, res.trades):
        assert rec.pnl.sum() * U.EQ0 - rec.financing * U.EQ0 == pytest.approx(tr.net_pnl, abs=1e-6)
        assert rec.financing <= 0                                   # only the 1% admin fee: never a credit
    assert any(r.financing < 0 for r in flat)                       # trades held past 17:00 New York pay it
    carry = U.trade_records("EUR_USD", res, spec, _book({"EUR": 10.0, "USD": 0.0}))
    longs = [(c, f) for c, f, t in zip(carry, flat, res.trades) if t.side > 0 and len(c.ts) > 6]
    assert longs and all(c.financing > f.financing for c, f in longs)   # long EUR earns the EUR rate


# ------------------------------------------------------------- prop ----
def test_prop_check_counts_trailing_breaches():
    idx = pd.date_range("2020-01-01", periods=6 * 900, freq="4h", tz="UTC")
    pnl = pd.Series(0.0, index=idx)
    pnl.iloc[::6] = 0.0005                                        # slow steady gains ...
    pnl.loc["2021-06-01":"2021-06-20"] = -0.004                   # ... then a 45% slide
    p = U.prop_check(pnl)
    assert p["max_dd"] > 0.05 and p["p_breach"] > 0
    calm = U.prop_check(pd.Series(0.0001, index=idx))
    assert calm["p_breach"] == 0 and calm["max_dd"] == 0


def test_prop_check_daily_limit():
    idx = pd.date_range("2020-01-01", periods=6 * 900, freq="4h", tz="UTC")
    pnl = pd.Series(0.0, index=idx)
    pnl.loc["2021-03-03 00:00":"2021-03-03 12:00"] = -0.011      # -4.4% inside one trading day
    pnl.loc["2021-03-04":"2021-03-05"] = 0.002                   # recovered: the trailing rule alone wouldn't fire
    p = U.prop_check(pnl, trail=0.5)
    assert p["worst_day"] > 0.03 and p["p_breach"] > 0
