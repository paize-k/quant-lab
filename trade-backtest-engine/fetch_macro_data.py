#!/usr/bin/env python
"""Download the public macro data the forex filters use, into data/macro/.

    python fetch_macro_data.py             # everything since 2010
    python fetch_macro_data.py --only calendar,rates

Writes:

* ``calendar.csv``: scheduled US high-impact releases (jobs, CPI, retail
  sales, GDP, FOMC decisions) in UTC. Release dates come from ALFRED's
  vintage list, FOMC dates from federalreserve.gov (scheduled meetings only).
* ``rates.csv``: short-term rate per currency with the time each value
  became public (``available_at``). See quant_lab.forex.macro.rates.
* ``cot_tff.csv``: CFTC Traders in Financial Futures positions for the six
  currency futures, weekly.

No API keys are needed. The DXY is not downloaded: it is rebuilt from the
OANDA candles you already have.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from quant_lab.forex.macro import sources  # noqa: E402
from quant_lab.forex.macro.calendar import US_RELEASES, EventCalendar, fomc_events, us_release_events  # noqa: E402
from quant_lab.forex.macro.rates import RATE_SOURCES, RateBook  # noqa: E402

HERE = Path(__file__).resolve().parent


def fetch_calendar(first_year: int, out: Path) -> None:
    events = []
    for name, (series, _) in US_RELEASES.items():
        dates = [d for d in sources.alfred_release_dates(series) if d.year >= first_year]
        print(f"  {name}: {len(dates)} release dates ({series})", file=sys.stderr)
        events += us_release_events(name, dates)
    fomc = sources.fomc_decision_dates(first_year)
    fomc = [d for d in fomc if d <= date.today().replace(year=date.today().year + 1)]
    print(f"  FOMC: {len(fomc)} scheduled decisions", file=sys.stderr)
    events += fomc_events(fomc)
    EventCalendar(events).to_csv(out / "calendar.csv")


def fetch_rates(first_year: int, out: Path) -> None:
    obs = {}
    for ccy, (sid, freq) in RATE_SOURCES.items():
        s = sources.fred_series(sid)
        s = s[s.index.year >= first_year - 1]
        print(f"  {ccy}: {sid} {freq}, {len(s)} values to {s.index[-1]:%Y-%m-%d}", file=sys.stderr)
        obs[ccy] = s
    RateBook.frame_from_observations(obs).to_csv(out / "rates.csv", index=False)


def fetch_cot(first_year: int, out: Path) -> None:
    df = sources.cot_tff(since=f"{first_year - 3}-01-01")   # 3 extra years to warm up the index
    print(f"  COT: {len(df)} rows, {df['report_date'].min():%Y-%m-%d} to {df['report_date'].max():%Y-%m-%d}",
          file=sys.stderr)
    df.to_csv(out / "cot_tff.csv", index=False, date_format="%Y-%m-%d")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(HERE / "data" / "macro"))
    ap.add_argument("--first-year", type=int, default=2010)
    ap.add_argument("--only", default="", help="comma list of: calendar,rates,cot")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    only = {x.strip() for x in a.only.split(",") if x.strip()}
    for key, fn in (("calendar", fetch_calendar), ("rates", fetch_rates), ("cot", fetch_cot)):
        if not only or key in only:
            print(key, file=sys.stderr)
            fn(a.first_year, out)
    print(f"saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
