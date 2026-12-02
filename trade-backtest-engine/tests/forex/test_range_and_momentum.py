from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from quant_lab.core.data import bars_from_dataframe
from quant_lab.forex.config import get_pair
from quant_lab.forex.data import add_modeled_spread
from quant_lab.forex.engine import run_backtest
from quant_lab.forex.momentum import daily_panel, tsmom, xsmom
from quant_lab.forex.strategies import RangeReversion

EUR = get_pair("EUR_USD")
UTC = timezone.utc


def frame(closes, hours=1, start=datetime(2024, 1, 2, tzinfo=UTC)):
    idx = pd.DatetimeIndex([start + timedelta(hours=hours * (i + 1)) for i in range(len(closes))])
    c = np.asarray(closes, dtype=float)
    o = np.r_[c[0], c[:-1]]
    df = pd.DataFrame({"open": o, "high": np.maximum(o, c) + 0.0002, "low": np.minimum(o, c) - 0.0002,
                       "close": c}, index=idx)
    return df


def test_range_reversion_fades_spikes_in_a_flat_market():
    rng = np.random.default_rng(5)
    c = 1.10 + rng.normal(0, 0.0004, 3000)       # pure noise around a fixed level
    c[::97] += 0.004                             # occasional spikes that snap back
    res = run_backtest(RangeReversion(max_bars=6), list(bars_from_dataframe(add_modeled_spread(frame(c), EUR),
                                                                           symbol="EUR_USD")), EUR)
    shorts = [t for t in res.trades if t.side < 0]
    assert shorts and sum(t.net_pnl for t in shorts) > 0


def _panel(drift):
    days = 900
    rng = np.random.default_rng(1)
    frames = {}
    for i, sym in enumerate(["EUR_USD", "GBP_USD", "AUD_USD", "USD_JPY", "USD_CHF", "USD_CAD"]):
        r = rng.normal(drift[i], 0.006, days * 6)
        c = np.exp(np.cumsum(r)) * (150 if "JPY" in sym else 1.1)
        df = frame(c, hours=4)
        df["bid_close"], df["ask_close"] = df["close"] * (1 - 5e-5), df["close"] * (1 + 5e-5)
        frames[sym] = df
    return daily_panel(frames)


def test_tsmom_profits_from_persistent_trends():
    net, cost, _ = tsmom(_panel([4e-4, -4e-4, 4e-4, -4e-4, 4e-4, -4e-4]), lookback=63)
    assert net[200:].sum() > 0 and cost.sum() > 0


def test_xsmom_buys_the_strong_and_sells_the_weak():
    # EUR strongest, CAD weakest (USD_CAD rising) every day
    net, _, _ = xsmom(_panel([6e-4, 0, 0, 0, 0, 6e-4]), lookback=63, n=1)
    assert net[200:].sum() > 0


def test_policy_rates_are_lagged_one_month_and_cover_all_currencies():
    from quant_lab.forex.momentum import policy_rates
    r = policy_rates()
    assert {"USD", "EUR", "GBP", "JPY", "CHF", "CAD", "AUD"} <= set(r.columns)
    # the Fed's March 2020 emergency cuts show up from April, not March
    assert r.loc["2020-03-01", "USD"] > 1.0 and r.loc["2020-04-01", "USD"] < 0.5


def test_carry_accrues_rate_difference_per_calendar_day():
    from quant_lab.forex.momentum import pair_carry
    idx = pd.DatetimeIndex(["2023-09-05", "2023-09-06", "2023-09-09"], tz="UTC")
    c = pair_carry(idx, ["USD_JPY"])["USD_JPY"]
    # USD ~5.4% vs JPY -0.1%: about 0.015% a day, three days' worth over the weekend
    assert 0.00013 < c.iloc[1] < 0.00017
    assert abs(c.iloc[2] - 3 * c.iloc[1]) < 1e-9
