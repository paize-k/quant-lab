"""fetch_macro_data.py: one failing website must not stop the other refreshes."""

import importlib.util
from datetime import date, timedelta
from pathlib import Path

import pytest

from quant_lab.forex.macro.calendar import EventCalendar, fomc_events, us_release_events

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture()
def fm():
    spec = importlib.util.spec_from_file_location("fetch_macro_data", ROOT / "fetch_macro_data.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _down(*_a, **_k):
    raise RuntimeError("The read operation timed out")


def test_calendar_keeps_saved_dates_when_alfred_times_out(fm, tmp_path, monkeypatch):
    past, ahead = date.today() - timedelta(days=30), date.today() + timedelta(days=10)
    EventCalendar(us_release_events("CPI", [past, ahead]) + fomc_events([past])).to_csv(tmp_path / "calendar.csv")
    monkeypatch.setattr(fm.sources, "alfred_release_dates", _down)
    monkeypatch.setattr(fm.sources, "fred_release_calendar", lambda rid, y: [ahead + timedelta(days=30)])
    monkeypatch.setattr(fm.sources, "fomc_decision_dates", lambda y: [past, ahead])

    with pytest.raises(fm.PartialRefresh):
        fm.fetch_calendar(2010, tmp_path)

    cal = EventCalendar.from_csv(tmp_path / "calendar.csv")
    cpi = sorted(e.ts.date() for e in cal.events if e.name == "CPI")
    assert past in cpi                                   # kept from the old file
    assert ahead + timedelta(days=30) in cpi             # fresh upcoming date
    assert len([e for e in cal.events if e.name == "FOMC decision"]) == 2


def test_calendar_untouched_when_every_source_fails(fm, tmp_path, monkeypatch):
    EventCalendar(fomc_events([date(2025, 1, 29)])).to_csv(tmp_path / "calendar.csv")
    before = (tmp_path / "calendar.csv").read_text()
    for name in ("alfred_release_dates", "fred_release_calendar", "fomc_decision_dates"):
        monkeypatch.setattr(fm.sources, name, _down)
    with pytest.raises(RuntimeError):
        fm.fetch_calendar(2010, tmp_path)
    assert (tmp_path / "calendar.csv").read_text() == before


def test_main_runs_later_steps_after_a_failure(fm, tmp_path, monkeypatch):
    ran = []
    monkeypatch.setattr(fm, "STEPS", (
        ("calendar", lambda y, out: _down()),
        ("rates", lambda y, out: ran.append("rates")),
        ("dxy", lambda y, out: ran.append("dxy")),
    ))
    monkeypatch.setattr(fm, "load_env", lambda: None)
    assert fm.main(["--out", str(tmp_path)]) == 1
    assert ran == ["rates", "dxy"]


def test_schedule_file_fills_upcoming_dates_when_fred_is_down(fm, tmp_path, monkeypatch):
    soon = date.today() + timedelta(days=20)
    sched = tmp_path / "schedule.csv"
    sched.write_text(f"# comment line\nname,date\nCPI,{soon}\nCPI,2001-01-01\nGDP,{soon}\n")
    real = fm.scheduled_dates
    monkeypatch.setattr(fm, "scheduled_dates", lambda name: real(name, sched))
    for name in ("alfred_release_dates", "fred_release_calendar"):
        monkeypatch.setattr(fm.sources, name, _down)
    monkeypatch.setattr(fm.sources, "fomc_decision_dates", lambda y: [])
    with pytest.raises(fm.PartialRefresh):
        fm.fetch_calendar(2010, tmp_path)
    cal = EventCalendar.from_csv(tmp_path / "calendar.csv")
    assert sorted((e.name, e.ts.date()) for e in cal.events) == [("CPI", soon), ("GDP", soon)]


def test_committed_schedule_parses(fm):
    for name in ("Non-farm payrolls", "CPI", "Retail sales", "GDP"):
        assert fm.scheduled_dates(name), name
