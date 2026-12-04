import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lse_convert as LC  # noqa: E402


def test_costs_are_one_tick_plus_commission_in_points():
    assert LC.cost_points(0.25, 50.0, 4.50) == pytest.approx(0.34)
    assert LC.cost_points(0.25, 20.0, 4.50) == pytest.approx(0.475)


def _raw(tmp_path):
    t = pd.date_range("2024-03-04 14:30", periods=10, freq="1min", tz="UTC")
    d = pd.DataFrame({"timestamp": t.strftime("%Y-%m-%dT%H:%M:%SZ"), "open": range(100, 110),
                      "high": range(101, 111), "low": range(99, 109), "close": range(100, 110), "volume": 10})
    d.iloc[:6].to_csv(tmp_path / "SP500_1m_a.csv", index=False)
    d.iloc[4:].to_csv(tmp_path / "SP500_1m_b.csv", index=False)     # overlapping chunk
    return sorted(tmp_path.glob("*.csv"))


def test_chunks_join_without_duplicates_and_m5_is_close_labelled(tmp_path):
    m1 = LC.read_raw(_raw(tmp_path))
    assert len(m1) == 10 and m1.index.is_unique
    m5 = LC.to_m5(m1, "open")
    # bars opening 14:30..14:34 make the 14:35 bar
    first = m5.iloc[0]
    assert m5.index[0] == pd.Timestamp("2024-03-04 14:35", tz="UTC")
    assert (first.open, first.high, first.low, first.close, first.volume) == (100, 105, 99, 104, 50)
    # close-labelled input shifts back one minute first
    assert LC.to_m5(m1, "close").index[0] == pd.Timestamp("2024-03-04 14:30", tz="UTC")


def test_bid_ask_are_centred_on_the_trade_price(tmp_path):
    m5 = LC.with_cost(LC.to_m5(LC.read_raw(_raw(tmp_path)), "open"), 0.34)
    r = m5.iloc[0]
    assert r.ask_close - r.bid_close == pytest.approx(0.34)
    assert (r.ask_close + r.bid_close) / 2 == pytest.approx(r.close)
