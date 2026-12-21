import numpy as np
import pandas as pd
import pytest

from quant_lab.forex import news_gold as G


def minutes(start_utc: str, closes, spread=0.0):
    """Close-labelled 1-minute bars; open = previous close."""
    idx = pd.date_range(pd.Timestamp(start_utc, tz="UTC") + pd.Timedelta(minutes=1), periods=len(closes), freq="1min")
    c = np.asarray(closes, float)
    o = np.r_[c[0], c[:-1]]
    df = pd.DataFrame({"open": o, "high": np.maximum(o, c), "low": np.minimum(o, c), "close": c}, index=idx)
    for k in ("open", "high", "low", "close"):
        df[f"bid_{k}"], df[f"ask_{k}"] = df[k] - spread / 2, df[k] + spread / 2
    return df


T = pd.Timestamp("2024-03-12 12:30", tz="UTC")     # CPI, 08:30 New York


def path():
    # 60 flat minutes before T at 2000, +10 in the first minute, then +1 a minute
    pre = [2000.0] * 60
    post = [2010.0] + [2010.0 + k for k in range(1, 40)]
    return minutes("2024-03-12 11:30", pre + post, spread=0.4)


def test_follow_buys_after_an_up_move_at_real_quotes():
    df = path()
    t = G.trades(G.Quotes(df), pd.DatetimeIndex([T]), w=1, e=5, h=10, mode="follow")
    row = t.iloc[0]
    assert row["move_bps"] == pytest.approx(10 / 2000 * 1e4)
    assert row["side"] == 1
    # entry: open of the minute starting T+5 = close of minute T+4 = 2014; exit: close of minute ending T+15 = 2024
    assert row["bps_mid"] == pytest.approx((2024 - 2014) / 2014 * 1e4)
    assert row["bps_net"] == pytest.approx((2024 - 0.2 - 2014 - 0.2) / 2014 * 1e4)
    f = G.trades(G.Quotes(df), pd.DatetimeIndex([T]), w=1, e=5, h=10, mode="fade").iloc[0]
    assert f["side"] == -1 and f["bps_mid"] == pytest.approx(-row["bps_mid"])


def test_entry_cannot_precede_the_first_move_and_missing_data_is_skipped():
    df = path()
    with pytest.raises(ValueError):
        G.trades(G.Quotes(df), pd.DatetimeIndex([T]), w=5, e=1, h=10)
    far = pd.DatetimeIndex([T + pd.Timedelta(days=3)])
    assert len(G.trades(G.Quotes(df), far, w=1, e=5, h=10)) == 0


def test_events_file_and_random_times():
    ev = G.load_events()
    assert set(ev["name"]) == {"CPI", "NFP", "PCE", "FOMC"}
    ny = pd.DatetimeIndex(ev["ts"]).tz_convert(G.NY)
    assert set(zip(ny.hour, ny.minute)) == {(8, 30), (14, 0)}
    sub = ev.iloc[:40]
    rt = G.random_times(sub, np.random.default_rng(0))
    assert len(rt) == len(sub)
    r_ny = rt.tz_convert(G.NY)
    assert (r_ny.weekday < 5).all()
    assert set(zip(r_ny.hour, r_ny.minute)) <= {(8, 30), (14, 0)}
    news_days = set(ny.date)
    assert not (set(r_ny.date) & news_days)
