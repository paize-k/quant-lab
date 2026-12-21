#!/usr/bin/env python
r"""Download the public macro data the forex filters use, into data/macro/.

    python fetch_macro_data.py             # everything since 2010
    python fetch_macro_data.py --only calendar

Writes:

* ``calendar.csv``: scheduled US high-impact releases (jobs, CPI, retail
  sales, GDP, FOMC decisions) in UTC. Release dates come from ALFRED's
  vintage list, FOMC dates from federalreserve.gov (scheduled meetings only).
* ``cot_tff.csv``: CFTC Traders in Financial Futures positions for the six
  currency futures, weekly.
* ``policy_rates_bis.csv``: central-bank policy rates from the BIS, a fresher
  copy of src/quant_lab/forex/data/policy_rates_bis.csv for the live carry
  filter (backtests keep using the committed file).
* ``dxy.csv``: the dollar index rebuilt from OANDA daily candles (needs your
  OANDA keys in .env; skipped with a note if they're missing).

Run it once a day (the Donchian paper bot re-reads these files while it runs),
for example with Windows Task Scheduler running refresh_macro.bat (from a
terminal in this folder):

    schtasks /Create /SC DAILY /ST 07:00 /TN "QuantLab macro refresh" /TR "\"%CD%\refresh_macro.bat\""

Only the DXY needs keys (your OANDA ones); everything else is public.

Each step runs on its own: if one website is down, the others still refresh
(the old file is kept for the failed one) and the script exits with code 1.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path
from typing import Callable, Iterable, List, Set

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from quant_lab.core.env import load_env  # noqa: E402

from quant_lab.forex.macro import sources  # noqa: E402
from quant_lab.forex.macro.calendar import (  # noqa: E402
    NEW_YORK, US_RELEASES, EventCalendar, fomc_events, us_release_events)

HERE = Path(__file__).resolve().parent


def _saved_dates(out: Path, name: str) -> List[date]:
    """Release dates (New York calendar days) for ``name`` in the calendar.csv
    already on disk: the fallback when a website is down."""
    path = out / "calendar.csv"
    if not path.exists():
        return []
    return sorted({e.ts.astimezone(NEW_YORK).date() for e in EventCalendar.from_csv(path).events
                   if e.name == name})


SCHEDULE_CSV = HERE / "src" / "quant_lab" / "forex" / "data" / "us_release_schedule.csv"


def scheduled_dates(name: str, path: Path = SCHEDULE_CSV) -> List[date]:
    """Upcoming release dates for ``name`` from the hand-copied official
    schedule (BLS, Census, BEA pages), the fallback for FRED's calendar."""
    if not path.exists():
        return []
    df = pd.read_csv(path, comment="#")
    return sorted(date.fromisoformat(d) for d in df.loc[df["name"] == name, "date"])


def _fetch_or_keep(what: str, fetch: Callable[[], Iterable[date]], keep: Iterable[date],
                   failures: List[str]) -> Set[date]:
    """``fetch()``, or the saved ``keep`` dates (with a note) if the site fails."""
    try:
        return set(fetch())
    except Exception as e:
        failures.append(what)
        kept = set(keep)
        print(f"  {what}: download failed ({e}); keeping {len(kept)} saved dates", file=sys.stderr)
        return kept


def fetch_calendar(first_year: int, out: Path) -> None:
    """Each source is tried on its own. ALFRED and FRED often time out from
    home connections; when one does, the dates already in calendar.csv are
    kept for that release, so one slow website never blanks the calendar or
    stops the other downloads. Upcoming dates also come from the official
    schedule in forex/data/us_release_schedule.csv, so they're there even
    when FRED never answers."""
    events, failures = [], []
    today, this_year = date.today(), date.today().year
    for name, (series, rid, _) in US_RELEASES.items():
        saved = _saved_dates(out, name)
        past = {d for d in _fetch_or_keep(f"{name} past dates (ALFRED {series})",
                                          lambda: sources.alfred_release_dates(series),
                                          [d for d in saved if d <= today], failures)
                if d.year >= first_year}
        ahead = _fetch_or_keep(  # next year's dates appear late in the year
            f"{name} upcoming dates (FRED)",
            lambda: {d for y in (this_year, this_year + 1) for d in sources.fred_release_calendar(rid, y)},
            [d for d in saved if d > today], failures)
        ahead = {d for d in ahead | set(scheduled_dates(name)) if d > today}
        print(f"  {name}: {len(past)} past release dates ({series}), {len(ahead)} upcoming", file=sys.stderr)
        events += us_release_events(name, sorted(past | ahead))
    fomc = _fetch_or_keep("FOMC dates (federalreserve.gov)", lambda: sources.fomc_decision_dates(first_year),
                          _saved_dates(out, "FOMC decision"), failures)
    print(f"  FOMC: {len(fomc)} scheduled decisions, {sum(d > today for d in fomc)} upcoming",
          file=sys.stderr)
    events += fomc_events(sorted(fomc))
    if len(failures) == 2 * len(US_RELEASES) + 1:
        raise RuntimeError("every calendar source failed; calendar.csv left as it was")
    EventCalendar(events).to_csv(out / "calendar.csv")
    if failures:
        raise PartialRefresh(f"calendar saved, but {len(failures)} source(s) failed: {', '.join(failures)}")


class PartialRefresh(RuntimeError):
    """A step saved its file but had to keep some old data."""


def fetch_rates(first_year: int, out: Path) -> None:
    df = sources.bis_policy_rates("2014-01")
    df.to_csv(out / "policy_rates_bis.csv", index=False)
    print(f"  BIS rates: {df['area'].nunique()} areas to {df['month'].max()}", file=sys.stderr)


def fetch_cot(first_year: int, out: Path) -> None:
    df = sources.cot_tff(since=f"{first_year - 3}-01-01")   # 3 extra years to warm up the index
    print(f"  COT: {len(df)} rows, {df['report_date'].min():%Y-%m-%d} to {df['report_date'].max():%Y-%m-%d}",
          file=sys.stderr)
    df.to_csv(out / "cot_tff.csv", index=False, date_format="%Y-%m-%d")


DXY_PAIRS = ("EUR_USD", "USD_JPY", "GBP_USD", "USD_CAD", "USD_SEK", "USD_CHF")


def fetch_dxy(first_year: int, out: Path) -> None:
    """Daily DXY from OANDA daily candles (last ~2 years, enough for the
    100-day trend). Each row is stamped with the candle's *close* time."""
    from quant_lab.forex.execution.oanda import OandaClient
    from quant_lab.forex.data.oanda import candles_from_oanda
    from quant_lab.forex.macro.dxy import dxy_from_closes
    try:
        client = OandaClient()
    except Exception as e:  # no keys: the bot falls back to "no DXY opinion"
        print(f"  DXY skipped: {e}", file=sys.stderr)
        return
    closes = {}
    for p in DXY_PAIRS:
        try:
            data = client.request("GET", f"/v3/instruments/{p}/candles", params={
                "price": "M", "granularity": "D", "count": 500,
                "alignmentTimezone": "UTC", "dailyAlignment": 0})
            closes[p] = candles_from_oanda(data, "D")["close"]
        except Exception as e:
            print(f"  {p}: {e}", file=sys.stderr)
    dxy = dxy_from_closes(pd.DataFrame(closes).ffill())
    dxy.rename_axis("ts").to_frame().to_csv(out / "dxy.csv")
    print(f"  DXY: {len(dxy)} days to {dxy.index[-1]:%Y-%m-%d}, last {dxy.iloc[-1]:.2f} "
          f"({'with' if 'USD_SEK' in closes else 'without'} USD/SEK)", file=sys.stderr)


STEPS = (("calendar", fetch_calendar), ("rates", fetch_rates), ("cot", fetch_cot), ("dxy", fetch_dxy))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "data" / "macro"))
    ap.add_argument("--first-year", type=int, default=2010)
    ap.add_argument("--only", default="", help="comma list of: calendar,rates,cot,dxy")
    a = ap.parse_args(argv)
    load_env()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    only = {x.strip() for x in a.only.split(",") if x.strip()}
    failed = []
    for key, fn in STEPS:
        if not only or key in only:
            print(key, file=sys.stderr)
            try:                     # one failing website must not stop the others
                fn(a.first_year, out)
            except Exception as e:
                failed.append(key)
                print(f"  {key} FAILED: {e}", file=sys.stderr)
    print(f"saved to {out}" + (f" (problems: {', '.join(failed)})" if failed else ""))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
