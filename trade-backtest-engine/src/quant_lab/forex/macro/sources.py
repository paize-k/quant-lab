"""Downloaders for the public macro data the filters use.

All sources are free and need no API key:

* **ALFRED** (FRED's archive of past data vintages): the list of dates each
  US statistic was *published* (a new vintage appears on every release day),
  which gives exact historical release dates for jobs, CPI, retail sales
  and GDP.
* **FRED release calendar**: the *upcoming* release dates for this year and
  next (ALFRED only knows releases that already happened).
* **federalreserve.gov**: FOMC meeting calendars (scheduled meetings only).
* **BIS statistics API**: central-bank policy rates (monthly, end of month),
  the same series as ``forex/data/policy_rates_bis.csv``.
* **CFTC public reporting API**: Traders in Financial Futures (TFF), the
  weekly Commitments of Traders report for currency futures.

The parsers are separate from the downloads so tests can feed them saved text.
"""

from __future__ import annotations

import io
import json
import re
import time as _time
import urllib.parse
import urllib.request
from datetime import date
from typing import Dict, Iterable, List, Optional

import pandas as pd

USER_AGENT = "quant-lab-macro/1.0 (research script)"
MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}

# CFTC contract market codes (CME currency futures, quoted as USD per unit of the currency)
COT_CODES: Dict[str, str] = {
    "EUR": "099741", "JPY": "097741", "GBP": "096742",
    "CHF": "092741", "CAD": "090741", "AUD": "232741", "NZD": "112741",
}
TFF_DATASET = "https://publicreporting.cftc.gov/resource/gpe5-46if.json"


def http_get(url: str, timeout: float = 120.0, retries: int = 3) -> str:
    last: Optional[Exception] = None
    for k in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read().decode("utf-8", errors="replace")
        except Exception as e:  # network hiccup: back off and retry
            last = e
            _time.sleep(2 * (k + 1))
    raise RuntimeError(f"GET {url} failed: {last}")


# ---------------------------------------------------------------- ALFRED ----
def parse_alfred_vintages(html: str) -> List[date]:
    m = re.search(r'name="form\[selected_vintage_dates\]\[\]"[^>]*>(.*?)</select>', html, re.S)
    if not m:
        raise ValueError("no vintage list found in the ALFRED page")
    return sorted({date.fromisoformat(d) for d in re.findall(r'value="(\d{4}-\d{2}-\d{2})"', m.group(1))})


def alfred_release_dates(series_id: str) -> List[date]:
    return parse_alfred_vintages(
        http_get(f"https://alfred.stlouisfed.org/series/downloaddata?seid={series_id}"))


_LONG_DATE = re.compile(r"(January|February|March|April|May|June|July|August|September|October|November|"
                        r"December) (\d{1,2}), (\d{4})")


def parse_fred_release_calendar(html: str) -> List[date]:
    """Dates on a FRED release-calendar page (``/releases/calendar?rid=..&y=..``)."""
    return sorted({date(int(y), MONTHS[m[:3].lower()], int(d)) for m, d, y in _LONG_DATE.findall(html)})


def fred_release_calendar(release_id: int, year: int) -> List[date]:
    return parse_fred_release_calendar(
        http_get(f"https://fred.stlouisfed.org/releases/calendar?rid={release_id}&y={year}"))


# ------------------------------------------------------------------ FOMC ----
def _decision_date(year: int, month_text: str, days_text: str) -> Optional[date]:
    months = [MONTHS[w[:3].lower()] for w in re.findall(r"[A-Za-z]+", month_text) if w[:3].lower() in MONTHS]
    days = [int(x) for x in re.findall(r"\d+", days_text)]
    if not months or not days:
        return None
    return date(year, months[-1], days[-1])  # decision = last day of the meeting


def parse_fomc_calendar(html: str) -> List[date]:
    """The current calendars page (recent years): one row per meeting."""
    out = []
    sections = re.split(r"(\d{4}) FOMC Meetings", html)
    for i in range(1, len(sections) - 1, 2):
        year, body = int(sections[i]), sections[i + 1]
        rows = re.findall(r'fomc-meeting__month[^>]*>\s*<strong>(.*?)</strong>.*?'
                          r'fomc-meeting__date[^>]*>(.*?)</div>', body, re.S)
        for month_text, days_text in rows:
            txt = re.sub(r"<[^>]+>", " ", days_text).lower()
            if "unscheduled" in txt or "notation" in txt or "call" in txt:
                continue
            d = _decision_date(year, month_text, txt)
            if d:
                out.append(d)
    return sorted(set(out))


def parse_fomc_historical(html: str) -> List[date]:
    """A historical year page (fomchistoricalYYYY.htm): one panel per meeting.
    Headings like "January 28-29 Meeting - 2020"; unscheduled meetings and
    conference calls have other wording and are skipped."""
    out = []
    for month_text, days_text, year in re.findall(
            r'panel-heading[^>]*>\s*([A-Za-z/]+)\s+([\d\-]+)\s+Meeting\s*-\s*(\d{4})\s*<', html):
        d = _decision_date(int(year), month_text, days_text)
        if d:
            out.append(d)
    return sorted(set(out))


def fomc_decision_dates(first_year: int) -> List[date]:
    html = http_get("https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm")
    dates = parse_fomc_calendar(html)
    start_current = min(d.year for d in dates) if dates else date.today().year
    for y in range(first_year, start_current):
        dates += parse_fomc_historical(
            http_get(f"https://www.federalreserve.gov/monetarypolicy/fomchistorical{y}.htm"))
    return sorted(set(d for d in dates if d.year >= first_year))


# ------------------------------------------------------------------- BIS ----
BIS_AREAS = ("US", "XM", "GB", "JP", "CH", "CA", "AU", "NZ")


def parse_bis_policy_csv(text: str) -> pd.DataFrame:
    """BIS SDMX CSV -> ``month, area, rate`` (the policy_rates_bis.csv format)."""
    df = pd.read_csv(io.StringIO(text), usecols=["REF_AREA", "TIME_PERIOD", "OBS_VALUE"])
    df = df.rename(columns={"REF_AREA": "area", "TIME_PERIOD": "month", "OBS_VALUE": "rate"}).dropna()
    return df[["month", "area", "rate"]].sort_values(["month", "area"]).reset_index(drop=True)


def bis_policy_rates(start: str = "2014-01") -> pd.DataFrame:
    return parse_bis_policy_csv(http_get(
        "https://stats.bis.org/api/v2/data/dataflow/BIS/WS_CBPOL/1.0/M." + "+".join(BIS_AREAS)
        + f"?startPeriod={start}&format=csv"))


# ------------------------------------------------------------------- COT ----
def parse_tff_rows(rows: Iterable[dict]) -> pd.DataFrame:
    code_to_ccy = {v: k for k, v in COT_CODES.items()}
    recs = []
    for r in rows:
        ccy = code_to_ccy.get(str(r.get("cftc_contract_market_code", "")).strip())
        if not ccy:
            continue
        recs.append({
            "report_date": pd.Timestamp(r["report_date_as_yyyy_mm_dd"][:10]),
            "currency": ccy,
            "open_interest": float(r["open_interest_all"]),
            "lev_long": float(r["lev_money_positions_long"]),
            "lev_short": float(r["lev_money_positions_short"]),
            "am_long": float(r["asset_mgr_positions_long"]),
            "am_short": float(r["asset_mgr_positions_short"]),
        })
    df = pd.DataFrame(recs)
    if df.empty:
        return df
    return df.drop_duplicates(["report_date", "currency"], keep="last").sort_values(["report_date", "currency"])


def cot_tff(since: str = "2006-01-01") -> pd.DataFrame:
    fields = ("report_date_as_yyyy_mm_dd,cftc_contract_market_code,open_interest_all,lev_money_positions_long,"
              "lev_money_positions_short,asset_mgr_positions_long,asset_mgr_positions_short")
    codes = ",".join(f"'{c}'" for c in COT_CODES.values())
    rows, offset = [], 0
    while True:
        q = urllib.parse.urlencode({
            "$select": fields, "$where": f"cftc_contract_market_code in({codes}) AND "
                                         f"report_date_as_yyyy_mm_dd >= '{since}T00:00:00'",
            "$order": "report_date_as_yyyy_mm_dd", "$limit": 50000, "$offset": offset})
        page = json.loads(http_get(f"{TFF_DATASET}?{q}"))
        rows += page
        if len(page) < 50000:
            break
        offset += 50000
    return parse_tff_rows(rows)
