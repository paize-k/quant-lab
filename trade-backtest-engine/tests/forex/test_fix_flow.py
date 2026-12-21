"""FX fix-flow windows: London local time, bid/ask costs, dollar direction."""

import numpy as np
import pandas as pd

from quant_lab.forex import fix_flow as F


def bars(prices_by_hour, days=("2024-01-08", "2024-07-08"), spread=0.0002):
    """H1 close-labelled bars; prices_by_hour maps London hour -> mid close."""
    rows = []
    for d in days:
        for h, p in prices_by_hour.items():
            ts = pd.Timestamp(f"{d} {h:02d}:00", tz=F.LONDON).tz_convert("UTC")
            rows.append((ts, p))
    idx = pd.DatetimeIndex([r[0] for r in rows])
    mid = np.array([r[1] for r in rows])
    return pd.DataFrame({"close": mid, "bid_close": mid - spread / 2, "ask_close": mid + spread / 2}, index=idx)


def test_usd_sign():
    assert F.usd_sign("EUR_USD") == -1 and F.usd_sign("USD_JPY") == 1 and F.usd_sign("EUR_GBP") == 0


def test_morning_long_dollar_shorts_eurusd_in_london_time_both_seasons():
    df = bars({7: 1.1000, 13: 1.0989})          # euro falls 10 bps from 07:00 to 13:00 London
    t = F.window_trades(df, "EUR_USD", 7 * 60, 13 * 60, usd_side=+1)
    assert len(t) == 2                          # winter (UTC+0) and summer (UTC+1) both found
    assert (t["side"] == -1).all()
    assert np.allclose(t["bps_mid"], 10.0, atol=0.01)
    assert (t["bps_net"] < t["bps_mid"]).all()  # paid the spread
    assert np.allclose(t["bps_mid"] - t["bps_net"], 2 * 0.0001 / 1.1 * 1e4, atol=0.05)


def test_reverse_and_evening_leg():
    df = bars({16: 1.1000, 22: 1.1011})
    ev = F.window_trades(df, "EUR_USD", 16 * 60, 22 * 60, usd_side=-1)   # short USD = long EUR_USD
    assert (ev["side"] == 1).all() and (ev["bps_mid"] > 9.9).all()
    rv = F.window_trades(df, "EUR_USD", 16 * 60, 22 * 60, usd_side=-1, mode="reverse")
    assert (rv["bps_mid"] < -9.9).all()
    both = F.legs_trades(bars({7: 1.1, 13: 1.1, 16: 1.1, 22: 1.1}), "USD_JPY", (420, 780), (960, 1320))
    assert len(both) == 4 and set(both["side"]) == {1.0, -1.0}
