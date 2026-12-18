import numpy as np
import pandas as pd

from quant_lab.research import congress as C


def _px():
    days = pd.bdate_range("2026-01-05", periods=30)
    rows = []
    for t, g in (("SPY", 0.0), ("AAA", 0.01)):
        c = 100 * (1 + g) ** np.arange(30)
        rows.append(pd.DataFrame({"date": days, "ticker": t, "open": c, "close": c}))
    return C.Prices.from_long(pd.concat(rows)), days


def _tr(rows):
    df = pd.DataFrame(rows, columns=["filer_name", "transaction_date", "filing_date", "ticker", "transaction_type"])
    df["security_type"] = "stock"
    df["amount_min_usd"] = 1001
    return C.clean_trades(df)


def test_entry_is_the_day_after_filing_and_sales_are_shorted():
    px, days = _px()
    tr = _tr([("A", "2026-01-05", "2026-01-07", "AAA", "Purchase"),
              ("A", "2026-01-05", "2026-01-07", "AAA", "Sale (Partial)"),
              ("A", "2026-01-05", "2026-01-07", "AAA", "Stock")])
    ev = C.events(tr, px, hold=5, cost=0.0)
    assert len(ev) == 2
    assert (ev["entry"] == days[3]).all()                # filed on day 2, entry the next trading day
    buy = ev[ev["side"] > 0].iloc[0]
    assert abs(buy["excess"] - (1.01 ** 4 - 1)) < 1e-9   # open of day 3 to close of day 7, SPY flat
    assert abs(ev[ev["side"] < 0].iloc[0]["excess"] + buy["excess"]) < 1e-12


def test_member_timing_enters_after_the_trade():
    px, days = _px()
    tr = _tr([("A", "2026-01-05", "2026-01-20", "AAA", "Purchase")])
    own = C.events(tr, px, hold=5, cost=0.0, from_trade_date=True)
    assert own["entry"].iat[0] == days[1]


def test_follow_best_only_uses_closed_copies():
    ev = pd.DataFrame({"filer": ["A"] * 7,
                       "filing_date": pd.to_datetime(["2026-01-01"] * 5 + ["2026-02-01", "2026-01-03"]),
                       "exit": pd.to_datetime(["2026-01-20"] * 5 + ["2026-03-01", "2026-02-01"]),
                       "excess": [0.1] * 5 + [0.0, 0.0]})
    ok = C.follow_best(ev, min_past=5)
    assert ok[5] and not ok[6]                         # on 3 Jan none of the five had closed yet


def test_daily_book_matches_single_copy():
    px, days = _px()
    tr = _tr([("A", "2026-01-05", "2026-01-07", "AAA", "Purchase")])
    ev = C.events(tr, px, hold=5, cost=0.0)
    d = C.daily_excess(ev, px, np.ones(len(ev), bool), cost=0.0)
    assert abs((1 + d).prod() - 1 - ev["excess"].iat[0]) < 1e-9
