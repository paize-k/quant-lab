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
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from quant_lab.core.env import load_env  # noqa: E402

from quant_lab.forex.macro import sources  # noqa: E402
from quant_lab.forex.macro.calendar import US_RELEASES, EventCalendar, fomc_events, us_release_events  # noqa: E402

HERE = Path(__file__).resolve().parent


def fetch_calendar(first_year: int, out: Path) -> None:
    events = []
    this_year = date.today().year
    for name, (series, rid, _) in US_RELEASES.items():
        past = {d for d in sources.alfred_release_dates(series) if d.year >= first_year}
        ahead = set()
        for y in (this_year, this_year + 1):          # next year's dates appear late in the year
            ahead |= {d for d in sources.fred_release_calendar(rid, y) if d > date.today()}
        print(f"  {name}: {len(past)} past release dates ({series}), {len(ahead)} upcoming", file=sys.stderr)
        events += us_release_events(name, sorted(past | ahead))
    fomc = sources.fomc_decision_dates(first_year)
    print(f"  FOMC: {len(fomc)} scheduled decisions, {sum(d > date.today() for d in fomc)} upcoming",
          file=sys.stderr)
    events += fomc_events(fomc)
    EventCalendar(events).to_csv(out / "calendar.csv")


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
    for key, fn in (("calendar", fetch_calendar), ("rates", fetch_rates), ("cot", fetch_cot), ("dxy", fetch_dxy)):
        if not only or key in only:
            print(key, file=sys.stderr)
            fn(a.first_year, out)
    print(f"saved to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
