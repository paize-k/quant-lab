import numpy as np
import pandas as pd
import pytest

from quant_lab.core.data import bars_from_dataframe
from quant_lab.forex.config import get_pair
from quant_lab.forex.data import (
    add_modeled_spread, candles_from_oanda, quotes_to_candles, rollover_mask, spread_in_pips,
    triple_swap_dates,
)

EUR = get_pair("EUR_USD")


def test_modeled_spread_widens_at_rollover():
    idx = pd.date_range("2026-03-02 20:15", periods=8, freq="15min", tz="UTC")
    df = pd.DataFrame({"open": 1.1, "high": 1.1005, "low": 1.0995, "close": 1.1, "volume": 1.0}, index=idx)
    out = add_modeled_spread(df, EUR)
    sp = spread_in_pips(out, EUR).round(4)
    mask = rollover_mask(out.index)
    assert set(sp[~mask]) == {1.6} and set(sp[mask]) == {4.8}
    bars = list(bars_from_dataframe(out, symbol="EUR_USD"))
    assert all(b.has_quotes for b in bars)


def test_quotes_to_candles():
    idx = pd.date_range("2026-03-02 10:00:01", periods=900, freq="1s", tz="UTC")
    bid = 1.1 + np.sin(np.arange(900) / 50) * 0.0005
    q = pd.DataFrame({"bid": bid, "ask": bid + 0.0001}, index=idx)
    c = quotes_to_candles(q, "5min")
    assert c.index[0] == pd.Timestamp("2026-03-02 10:05", tz="UTC")
    assert (c["ask_close"] - c["bid_close"]).round(6).eq(0.0001).all()
    assert (c["high"] >= c["low"]).all()


def test_oanda_parser_shifts_to_close_and_drops_incomplete():
    payload = {"instrument": "EUR_USD", "granularity": "M15", "candles": [
        {"time": "2026-03-02T10:00:00.000000000Z", "complete": True, "volume": 120,
         "bid": {"o": "1.10000", "h": "1.10100", "l": "1.09950", "c": "1.10050"},
         "ask": {"o": "1.10010", "h": "1.10110", "l": "1.09960", "c": "1.10060"}},
        {"time": "2026-03-02T10:15:00.000000000Z", "complete": False, "volume": 5,
         "bid": {"o": "1.10050", "h": "1.10050", "l": "1.10050", "c": "1.10050"},
         "ask": {"o": "1.10060", "h": "1.10060", "l": "1.10060", "c": "1.10060"}},
    ]}
    df = candles_from_oanda(payload)
    assert len(df) == 1
    assert df.index[0] == pd.Timestamp("2026-03-02 10:15", tz="UTC")
    assert df["close"].iloc[0] == pytest.approx(1.10055)
    assert df["ask_high"].iloc[0] == pytest.approx(1.1011)
    with pytest.raises(ValueError):
        candles_from_oanda(payload["candles"])  # no granularity


def test_triple_swap_dates():
    days = pd.date_range("2026-03-02", "2026-03-08").date
    assert [d.isoformat() for d in triple_swap_dates(days, EUR)] == ["2026-03-04"]
