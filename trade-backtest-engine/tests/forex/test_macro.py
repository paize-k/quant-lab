"""Macro filters: point-in-time data, calendar, parsers, filters, wrapper."""

from datetime import date, datetime, timedelta, timezone

import numpy as np
import pandas as pd
import pytest

from quant_lab.core.strategy import BaseStrategy, StrategyState
from quant_lab.core.types import Bar, Position, Side, Signal, SignalAction
from quant_lab.forex.macro import (
    CarryFilter, CotBook, CotFilter, DxyTrendFilter, Event, EventCalendar, EventFilter, MacroFiltered,
    PointInTime, RandomFilter, RateBook, dxy_from_closes, mask_weights,
)
from quant_lab.forex.macro import sources
from quant_lab.forex.macro.calendar import et_to_utc, fomc_events, us_release_events
from quant_lab.forex.macro.cot import cot_index, report_available_at
from quant_lab.forex.macro.dxy import dxy_trend
from quant_lab.forex.macro.rates import available_at

UTC = timezone.utc


def ts(s: str) -> datetime:
    return pd.Timestamp(s, tz="UTC").to_pydatetime()


# ------------------------------------------------------------ point in time --
def test_point_in_time_never_returns_unpublished_values():
    pit = PointInTime(pd.Series([1.0, 2.0], index=pd.DatetimeIndex([ts("2024-01-02"), ts("2024-01-05")])))
    assert pit.asof(ts("2024-01-01")) is None
    assert pit.asof(ts("2024-01-02")) == 1.0          # usable at the exact publication time
    assert pit.asof(ts("2024-01-04 23:59")) == 1.0
    assert pit.asof(ts("2024-01-05")) == 2.0
    idx = pd.DatetimeIndex([ts("2024-01-01"), ts("2024-01-03"), ts("2024-01-06")])
    assert np.isnan(pit.asof_index(idx).iloc[0]) and list(pit.asof_index(idx).iloc[1:]) == [1.0, 2.0]


def test_point_in_time_rejects_naive_index():
    with pytest.raises(ValueError):
        PointInTime(pd.Series([1.0], index=pd.DatetimeIndex(["2024-01-01"])))


# ------------------------------------------------------------------ rates --
def test_rate_publication_lags():
    daily = available_at(pd.DatetimeIndex(["2024-03-04"]), "daily")
    monthly = available_at(pd.DatetimeIndex(["2024-03-01"]), "monthly")
    assert daily[0] == pd.Timestamp("2024-03-06", tz="UTC")        # observed Mon, usable Wed
    assert monthly[0] == pd.Timestamp("2024-04-02", tz="UTC")      # March average, usable 2 April


def test_rate_differential_is_base_minus_quote_point_in_time():
    obs = {"USD": pd.Series([5.0, 4.0], index=pd.DatetimeIndex(["2024-01-01", "2024-06-01"])),
           "JPY": pd.Series([0.0], index=pd.DatetimeIndex(["2023-12-01"]))}
    frame = RateBook.frame_from_observations({"USD": obs["USD"], "JPY": obs["JPY"]})
    book = RateBook.from_frame(frame)
    assert book.differential("USD_JPY", ts("2024-01-02")) is None       # USD 1 Jan not public until 3 Jan
    assert book.differential("USD_JPY", ts("2024-01-03")) == pytest.approx(5.0)
    assert book.differential("USD_JPY", ts("2024-06-02")) == pytest.approx(5.0)  # cut not public yet
    assert book.differential("USD_JPY", ts("2024-06-03")) == pytest.approx(4.0)
    assert book.differential("EUR_USD", ts("2024-06-03")) is None


# --------------------------------------------------------------- calendar --
def test_new_york_times_follow_daylight_saving():
    assert et_to_utc(date(2024, 1, 5), datetime.min.time().replace(hour=8, minute=30)).hour == 13
    assert et_to_utc(date(2024, 7, 5), datetime.min.time().replace(hour=8, minute=30)).hour == 12


def test_calendar_near_window_and_currency():
    cal = EventCalendar(us_release_events("Non-farm payrolls", [date(2024, 7, 5)]))
    ev = ts("2024-07-05 12:30")
    one_h = timedelta(hours=1)
    assert cal.near(ev - timedelta(minutes=59), ["EUR", "USD"], one_h, one_h)
    assert cal.near(ev + timedelta(minutes=59), ["USD"], one_h, one_h)
    assert not cal.near(ev - timedelta(minutes=61), ["USD"], one_h, one_h)
    assert not cal.near(ev + timedelta(minutes=61), ["USD"], one_h, one_h)
    assert not cal.near(ev, ["EUR", "JPY"], one_h, one_h)
    assert cal.next_event(ev - one_h, ["USD"]) == ev


def test_calendar_csv_round_trip(tmp_path):
    cal = EventCalendar(fomc_events([date(2024, 7, 31)]) + [Event(ts("2024-07-18 12:15"), "EUR", "ECB", "high")])
    cal.to_csv(tmp_path / "c.csv")
    back = EventCalendar.from_csv(tmp_path / "c.csv")
    assert [(e.ts, e.currency, e.name) for e in back.events] == [(e.ts, e.currency, e.name) for e in cal.events]
    assert back.events[1].ts == ts("2024-07-31 18:00")          # 14:00 New York in summer


# ---------------------------------------------------------------- parsers --
FOMC_CURRENT = """<h4><a>2026 FOMC Meetings</a></h4>
<div class="fomc-meeting__month col"><strong>January</strong></div><div class="fomc-meeting__date col">27-28</div>
<div class="fomc-meeting__month col"><strong>Apr/May</strong></div><div class="fomc-meeting__date col">30-1*</div>
<div class="fomc-meeting__month col"><strong>October</strong></div><div class="fomc-meeting__date col">14 (unscheduled)</div>
"""
FOMC_HISTORICAL = """<h5 class="panel-heading panel-heading--shaded">January 28-29 Meeting - 2020</h5>
<h5 class="panel-heading panel-heading--shaded">March 2 (unscheduled) Meeting - 2020</h5>
<h5 class="panel-heading panel-heading--shaded">March 15 Meeting - 2020</h5>"""
ALFRED = """<select id="form_selected_vintage_dates" name="form[selected_vintage_dates][]" size="10" multiple>
<option value="2024-06-07">2024-06-07</option><option value="2024-07-05">2024-07-05</option></select>"""


def test_fomc_parsers_take_decision_day_and_skip_unscheduled():
    assert sources.parse_fomc_calendar(FOMC_CURRENT) == [date(2026, 1, 28), date(2026, 5, 1)]
    assert sources.parse_fomc_historical(FOMC_HISTORICAL) == [date(2020, 1, 29), date(2020, 3, 15)]


def test_alfred_vintages_are_release_dates():
    assert sources.parse_alfred_vintages(ALFRED) == [date(2024, 6, 7), date(2024, 7, 5)]


def test_fred_csv_skips_missing_values():
    s = sources.parse_fred_csv("observation_date,DFF\n2024-01-01,5.33\n2024-01-02,.\n2024-01-03,5.31\n")
    assert list(s.values) == [5.33, 5.31]


def test_tff_rows_map_contract_codes():
    rows = [{"report_date_as_yyyy_mm_dd": "2024-01-02T00:00:00.000", "cftc_contract_market_code": "099741",
             "open_interest_all": "100", "lev_money_positions_long": "30", "lev_money_positions_short": "10",
             "asset_mgr_positions_long": "5", "asset_mgr_positions_short": "1"},
            {"report_date_as_yyyy_mm_dd": "2024-01-02T00:00:00.000", "cftc_contract_market_code": "999999",
             "open_interest_all": "1", "lev_money_positions_long": "1", "lev_money_positions_short": "1",
             "asset_mgr_positions_long": "1", "asset_mgr_positions_short": "1"}]
    df = sources.parse_tff_rows(rows)
    assert list(df["currency"]) == ["EUR"] and df["lev_long"].iloc[0] == 30


# -------------------------------------------------------------------- COT --
def test_cot_release_lag_and_shutdown_delay():
    at = report_available_at(pd.Series(pd.to_datetime(["2024-01-02", "2019-01-08"])))
    assert at.iloc[0] == pd.Timestamp("2024-01-09", tz="UTC")
    assert at.iloc[1] == pd.Timestamp("2019-03-09", tz="UTC")


def test_cot_index_uses_only_the_past():
    net = pd.Series(np.random.default_rng(0).normal(size=60))
    a = cot_index(net, 20)
    b = cot_index(pd.concat([net, pd.Series([99.0, -99.0])], ignore_index=True), 20)
    pd.testing.assert_series_equal(a, b.iloc[:60])       # adding later data changes nothing earlier
    assert b.iloc[60] == 1.0 and b.iloc[61] == 0.0


def _cot_book(eur_net_path):
    dates = pd.date_range("2020-01-07", periods=len(eur_net_path), freq="7D")
    raw = pd.DataFrame({"report_date": dates, "currency": "EUR", "open_interest": 100.0,
                        "lev_long": 50 + np.asarray(eur_net_path) / 2, "lev_short": 50 - np.asarray(eur_net_path) / 2,
                        "am_long": 0.0, "am_short": 0.0})
    return CotBook(raw, lookback=10), dates


# -------------------------------------------------------------------- DXY --
def test_dxy_formula_matches_ice_with_all_six():
    row = {"EUR_USD": 1.10, "USD_JPY": 150.0, "GBP_USD": 1.27, "USD_CAD": 1.36, "USD_SEK": 10.5, "USD_CHF": 0.88}
    expect = 50.14348112 * 1.10 ** -0.576 * 150 ** 0.136 * 1.27 ** -0.119 * 1.36 ** 0.091 * 10.5 ** 0.042 * 0.88 ** 0.036
    got = dxy_from_closes(pd.DataFrame([row], index=pd.DatetimeIndex([ts("2024-01-02")])))
    assert got.iloc[0] == pytest.approx(expect)
    assert 100 < expect < 110


def test_dxy_trend_sign():
    idx = pd.date_range("2024-01-01", periods=30, freq="D", tz="UTC")
    up = dxy_trend(pd.Series(np.linspace(100, 110, 30), index=idx), sma_days=10)
    assert up.asof(idx[5]) is None and up.asof(idx[-1]) == 1.0


# ---------------------------------------------------------------- filters --
def test_event_filter_and_flatten():
    cal = EventCalendar(us_release_events("CPI", [date(2024, 7, 11)]))
    f = EventFilter(cal, 60, 30, flatten_minutes=60)
    ev = ts("2024-07-11 12:30")
    assert not f.allows("EUR_USD", 1, ev - timedelta(minutes=45))
    assert not f.allows("EUR_USD", -1, ev + timedelta(minutes=20))
    assert f.allows("EUR_USD", 1, ev + timedelta(minutes=31))
    assert f.allows("EUR_JPY", 1, ev)                       # no USD leg
    assert f.should_flatten("GBP_USD", ev - timedelta(minutes=30))
    assert not f.should_flatten("GBP_USD", ev + timedelta(minutes=1))


def test_carry_filter_blocks_paying_trades():
    frame = RateBook.frame_from_observations({"USD": pd.Series([5.0], index=pd.DatetimeIndex(["2024-01-01"])),
                                              "JPY": pd.Series([0.0], index=pd.DatetimeIndex(["2023-11-01"]))})
    f = CarryFilter(RateBook.from_frame(frame), max_pay=0.0)
    t = ts("2024-02-01")
    assert f.allows("USD_JPY", 1, t) and not f.allows("USD_JPY", -1, t)
    assert f.allows("USD_JPY", -1, ts("2023-12-01"))        # rates unknown then: no opinion


def test_dxy_filter_trades_with_the_dollar():
    idx = pd.DatetimeIndex([ts("2024-01-01")])
    f = DxyTrendFilter(PointInTime(pd.Series([1.0], index=idx)))     # dollar up-trend
    t = ts("2024-01-02")
    assert f.allows("USD_JPY", 1, t) and not f.allows("USD_JPY", -1, t)
    assert f.allows("EUR_USD", -1, t) and not f.allows("EUR_USD", 1, t)
    assert f.allows("EUR_JPY", 1, t)


def test_cot_filter_blocks_crowded_side():
    book, dates = _cot_book(list(range(-10, 20)))       # speculators ever more long EUR
    f = CotFilter(book, extreme=0.85)
    t = (dates[-1] + pd.Timedelta(days=8)).tz_localize("UTC").to_pydatetime()
    assert book.crowding("EUR", t) == 1.0
    assert not f.allows("EUR_USD", 1, t)          # buying a crowded long
    assert f.allows("EUR_USD", -1, t)
    assert not f.allows("EUR_JPY", 1, t)          # long EUR via the cross too


def test_random_filter_is_deterministic_and_hits_its_rate():
    f = RandomFilter(0.3, seed=4)
    times = [ts("2024-01-01") + timedelta(hours=h) for h in range(5000)]
    a = [f.allows("EUR_USD", 1, t) for t in times]
    assert a == [RandomFilter(0.3, seed=4).allows("EUR_USD", 1, t) for t in times]
    assert 0.27 < 1 - np.mean(a) < 0.33


def test_mask_weights_zeroes_rejected_positions():
    idx = pd.DatetimeIndex([ts("2024-01-02"), ts("2024-01-03")])
    w = pd.DataFrame({"USD_JPY": [0.5, -0.5], "EUR_JPY": [0.2, 0.0]}, index=idx)
    f = DxyTrendFilter(PointInTime(pd.Series([1.0], index=pd.DatetimeIndex([ts("2024-01-01")]))))
    out = mask_weights(w, [f])
    assert list(out["USD_JPY"]) == [0.5, 0.0] and list(out["EUR_JPY"]) == [0.2, 0.0]


# ---------------------------------------------------------------- wrapper --
class _Scripted(BaseStrategy):
    name = "scripted"
    default_params = {}

    def __init__(self, script):
        super().__init__()
        self.script = script

    def on_bar(self, bar, state):
        return self.script.get(bar.ts, Signal.hold())


def _bar(t):
    return Bar(ts=t, open=1.1, high=1.101, low=1.099, close=1.1, symbol="EUR_USD")


def test_wrapper_vetoes_entries_but_never_exits():
    ev = ts("2024-07-11 12:30")
    cal = EventCalendar(us_release_events("CPI", [date(2024, 7, 11)]))
    enter = Signal(SignalAction.ENTER_LONG, stop_loss=1.09)
    script = {ev: enter, ev + timedelta(hours=3): enter, ev + timedelta(hours=4): Signal(SignalAction.EXIT)}
    w = MacroFiltered(_Scripted(script), [EventFilter(cal, 60, 60)])
    st = StrategyState(equity=1e5)
    assert w.on_bar(_bar(ev), st).action is SignalAction.HOLD
    assert w.on_bar(_bar(ev + timedelta(hours=3)), st).action is SignalAction.ENTER_LONG
    st.position = Position(Side.LONG, 1000, 1.1)
    assert w.on_bar(_bar(ev + timedelta(hours=4)), st).action is SignalAction.EXIT
    assert w.blocked == {"events -60/+60m": 1} and w.entries_seen == 2


def test_wrapper_flattens_before_event():
    ev = ts("2024-07-11 12:30")
    cal = EventCalendar(us_release_events("CPI", [date(2024, 7, 11)]))
    w = MacroFiltered(_Scripted({}), [EventFilter(cal, 60, 60, flatten_minutes=60)])
    st = StrategyState(equity=1e5, position=Position(Side.LONG, 1000, 1.1))
    assert w.on_bar(_bar(ev - timedelta(minutes=30)), st).action is SignalAction.EXIT
    assert w.on_bar(_bar(ev - timedelta(minutes=90)), st).action is SignalAction.HOLD
