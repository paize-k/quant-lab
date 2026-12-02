"""Macro filters in a live bot: file reloads, warnings, block logging, runner."""

import os
from datetime import date, datetime, timezone

import pandas as pd

import run_forex_bot
from quant_lab.core.live import StateStore
from quant_lab.core.strategy import BaseStrategy, StrategyState
from quant_lab.core.types import Bar, Signal, SignalAction
from quant_lab.dashboard import data as D
from quant_lab.forex.macro import Event, EventCalendar, MacroFiltered, PointInTime, RateBook
from quant_lab.forex.macro import sources
from quant_lab.forex.macro.calendar import us_release_events
from quant_lab.forex.macro.filters import CarryFilter, DxyTrendFilter, EventFilter
from quant_lab.forex.macro.live import LiveMacro

NOW = datetime(2024, 7, 10, 12, 0, tzinfo=timezone.utc)


def ts(s):
    return pd.Timestamp(s, tz="UTC").to_pydatetime()


def _write_macro(d, cpi_day=date(2024, 7, 11), dxy_last="2024-07-09"):
    EventCalendar(us_release_events("CPI", [cpi_day])).to_csv(d / "calendar.csv")
    idx = pd.date_range(end=dxy_last, periods=150, freq="D", tz="UTC")
    pd.DataFrame({"DXY": [100 + i * 0.01 for i in range(150)]}, index=idx.rename("ts")).to_csv(d / "dxy.csv")


def _rates():
    return RateBook.from_wide(pd.DataFrame({"USD": [5.0], "JPY": [0.0], "EUR": [4.0]},
                                           index=pd.DatetimeIndex([ts("2024-01-01")])))


def test_live_macro_loads_what_exists_and_warns_once_a_day(tmp_path):
    _write_macro(tmp_path)
    warnings = []
    lm = LiveMacro(tmp_path, ["carry", "dxy", "cot", "events"], rates=_rates(), on_warning=warnings.append,
                   clock=lambda: NOW)
    kinds = {type(f) for f in lm}
    assert kinds == {CarryFilter, DxyTrendFilter, EventFilter}          # no COT file: that one is off
    assert len([w for w in warnings if "'cot' is off" in w]) == 1
    list(lm), list(lm)
    assert len([w for w in warnings if "'cot' is off" in w]) == 1        # not repeated the same day


def test_live_macro_rereads_files_when_they_change(tmp_path):
    _write_macro(tmp_path, cpi_day=date(2024, 7, 11))
    lm = LiveMacro(tmp_path, ["events"], check_every=0.0, clock=lambda: NOW)
    ev = next(iter(lm))
    assert not ev.allows("EUR_USD", 1, ts("2024-07-11 12:30"))
    _write_macro(tmp_path, cpi_day=date(2024, 7, 12))
    os.utime(tmp_path / "calendar.csv", (1e9, 2e9))                  # make sure the mtime differs
    ev = next(iter(lm))
    assert ev.allows("EUR_USD", 1, ts("2024-07-11 12:30"))
    assert not ev.allows("EUR_USD", 1, ts("2024-07-12 12:30"))


def test_health_flags_stale_data(tmp_path):
    _write_macro(tmp_path, cpi_day=date(2024, 5, 1), dxy_last="2024-06-01")
    lm = LiveMacro(tmp_path, ["events", "dxy"], clock=lambda: NOW)
    problems = " | ".join(lm.health())
    assert "no US event in the next 35 days" in problems and "dollar index" in problems


def test_explain_gives_readable_reasons():
    cal = EventCalendar(us_release_events("CPI", [date(2024, 7, 11)]))
    assert "CPI" in EventFilter(cal).explain("EUR_USD", 1, ts("2024-07-11 12:00"))
    assert EventFilter(cal).explain("EUR_USD", 1, ts("2024-07-11 15:00")) is None
    r = CarryFilter(_rates()).explain("USD_JPY", -1, NOW)
    assert "pays 5.00%/yr" in r and "USD 5.00%" in r
    up = DxyTrendFilter(PointInTime(pd.Series([1.0], index=pd.DatetimeIndex([ts("2024-01-01")]))))
    assert "dollar index trend is up" in up.explain("EUR_USD", 1, NOW)


class _AlwaysLong(BaseStrategy):
    name = "always_long"
    default_params = {}

    def on_bar(self, bar, state):
        return Signal(SignalAction.ENTER_LONG, stop_loss=bar.close - 0.01)


def test_blocked_entries_reach_the_callback():
    seen = []
    w = MacroFiltered(_AlwaysLong(), [CarryFilter(_rates())], pair="EUR_USD",
                      on_block=seen.append)
    bar = Bar(ts=NOW, open=1.1, high=1.101, low=1.099, close=1.1, symbol="EUR_USD")
    assert w.on_bar(bar, StrategyState(equity=1e5)).action is SignalAction.HOLD   # long EUR pays 1%
    assert seen[0]["pair"] == "EUR_USD" and seen[0]["side"] == "long"
    assert seen[0]["filter"].startswith("carry") and "pays 1.00%/yr" in seen[0]["reason"]


def test_macro_block_event_is_readable_by_the_dashboard(tmp_path):
    # The dashboard's blocked-signals view reads macro_block events by these fields.
    db = tmp_path / "x.db"
    st = StateStore(db, "EUR_USD")
    st.log_event("macro_block", "info", pair="EUR_USD", side="long", filter="carry", reason="pays 1%",
                 bar_ts="2024-07-10T12:00:00+00:00")
    st.log_event("bar", "info", close=1.1)
    st.close()
    ev = D.events(db, "EUR_USD", kinds=["macro_block"])
    assert len(ev) == 1
    assert {"pair", "side", "filter", "reason", "bar_ts"} <= set(ev["data"].iloc[0])


def test_fred_release_calendar_parser():
    html = "<td>Friday December 04, 2026 7:30 am</td><td>Friday January 08, 2027</td>"
    assert sources.parse_fred_release_calendar(html) == [date(2026, 12, 4), date(2027, 1, 8)]


# ----------------------------------------------------------------- runner --
def test_runner_refuses_oanda_without_its_own_account(monkeypatch, capsys):
    monkeypatch.delenv("OANDA_DONCHIAN_ACCOUNT_ID", raising=False)
    monkeypatch.setattr(run_forex_bot, "load_env", lambda: None)
    assert run_forex_bot.main(["--strategy", "donchian", "--broker", "oanda"]) == 2
    assert "OANDA_DONCHIAN_ACCOUNT_ID" in capsys.readouterr().err


def test_runner_donchian_paper_with_macro_filters(tmp_path, monkeypatch):
    monkeypatch.setattr(run_forex_bot, "load_env", lambda: None)
    macro = tmp_path / "macro"
    macro.mkdir()
    # a "news event" every hour around the synthetic data, so entries are always blacked out
    from quant_lab.forex.data.synthetic import synthetic_fx
    from quant_lab.forex.config import get_pair
    idx = synthetic_fx(get_pair("EUR_USD"), days=120).index
    EventCalendar([Event(t.to_pydatetime(), "USD", "test", "high")
                   for t in pd.date_range(idx[0], idx[-1], freq="1h")]).to_csv(macro / "calendar.csv")
    db = tmp_path / "d.db"
    rc = run_forex_bot.main(["--strategy", "donchian", "--pairs", "EUR_USD", "--days", "120",
                             "--macro", "events", "--macro-dir", str(macro), "--db", str(db),
                             "--warmup-bars", "200"])
    assert rc == 0
    st = StateStore(db, "EUR_USD")
    assert st.events("macro_filters")[0]["data"]["enabled"] == ["events"]
    blocks = st.events("macro_block")
    assert blocks and blocks[0]["data"]["filter"].startswith("events")
    assert st.trades() == []                       # every entry was vetoed
