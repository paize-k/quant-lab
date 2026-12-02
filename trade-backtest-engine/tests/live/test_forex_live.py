import json
from datetime import datetime, timezone

import pytest

from quant_lab.core.data import bars_from_dataframe
from quant_lab.core.live import BracketRequest, FillKind, Leg, ReplayFeed, StateStore
from quant_lab.core.live.broker import BrokerError
from quant_lab.core.types import OrderType
from quant_lab.forex.config import get_pair
from quant_lab.forex.config.risk import ForexRiskLimits
from quant_lab.forex.data import add_modeled_spread
from quant_lab.forex.data.synthetic import synthetic_fx
from quant_lab.forex.engine import run_backtest
from quant_lab.forex.execution import CurrencyExposureGuard, OandaAdapter, OandaClient, build_forex_bot
from quant_lab.forex.strategies import AsianRangeReversion, LondonNYBreakout


@pytest.mark.parametrize("cls", [LondonNYBreakout, AsianRangeReversion])
def test_paper_bot_reproduces_backtest_on_synthetic_fx(cls):
    pair = get_pair("EUR_USD")
    data = list(bars_from_dataframe(add_modeled_spread(synthetic_fx(pair, days=30), pair), symbol="EUR_USD"))
    bt = run_backtest(cls(), data, pair)
    bot, broker = build_forex_bot(cls(), pair, db_path=":memory:")
    bot.run(ReplayFeed(data, hooks=[broker.on_bar]))
    live = bot.store.trades()
    assert len(bt.trades) >= 5
    assert [(t.entry_price, t.exit_price, t.exit_reason) for t in bt.trades] == \
           [(t["entry_price"], t["exit_price"], t["exit_reason"]) for t in live]
    assert sum(t.net_pnl for t in bt.trades) == pytest.approx(sum(t["net_pnl"] for t in live))


def test_exposure_guard_counts_currency_legs_across_pairs():
    from quant_lab.core.live.types import WorkingBracket
    store = StateStore(":memory:", "EUR_USD")
    guard = CurrencyExposureGuard(store, ForexRiskLimits(max_currency_exposure=0.01))
    eq = 100_000
    # long EUR/USD (short USD) and long GBP/USD (short USD): USD at -1.0%
    for i, sym in enumerate(("EUR_USD", "GBP_USD")):
        store.for_bot(sym).add_bracket(WorkingBracket(f"b{i}", sym, 1, 1.0, [Leg(1, None)]), "market", None, 500)
    assert "USD" in guard("USD_CHF", -1, 500, eq)       # short USD/CHF = short USD again: blocked
    assert guard("USD_CHF", +1, 500, eq) is None        # long USD reduces exposure: allowed
    assert "EUR" in guard("EUR_JPY", 1, 600, eq)        # EUR would be +1.1%


# ----------------------------------------------------------------- OANDA
class FakeOanda:
    def __init__(self):
        self.calls, self.trades, self.txns = [], [], []
        self.bid, self.ask = 1.10000, 1.10016

    def __call__(self, method, url, headers, body):
        assert headers["Authorization"] == "Bearer tok"
        assert url.startswith("https://api-fxpractice.oanda.com/v3/accounts/acc")
        path = url.split("/v3/accounts/acc", 1)[1]
        self.calls.append((method, path, json.loads(body) if body else None))
        if path == "/summary":
            return 200, {"account": {"balance": "1000.0", "NAV": "1010.0", "currency": "GBP"},
                         "lastTransactionID": "10"}
        if path == "/openPositions":
            return 200, {"positions": []}
        if path == "/openTrades":
            return 200, {"trades": self.trades}
        if path.startswith("/pricing"):
            return 200, {"prices": [{"tradeable": True, "bids": [{"price": f"{self.bid:.5f}"}],
                                     "asks": [{"price": f"{self.ask:.5f}"}]}]}
        if path == "/pendingOrders":
            return 200, {"orders": []}
        if path == "/orders" and method == "POST":
            o = json.loads(body)["order"]
            tid = str(100 + len(self.trades))
            self.trades.append({"id": tid, "instrument": o["instrument"], "clientExtensions": o["tradeClientExtensions"]})
            return 201, {"orderFillTransaction": {"tradeOpened": {"tradeID": tid}}}
        if path.startswith("/transactions/sinceid"):
            return 200, {"transactions": self.txns, "lastTransactionID": "13"}
        if method == "PUT":
            return 200, {}
        return 404, {"errorMessage": "not faked: " + path}


def oanda():
    fake = FakeOanda()
    cursors = []
    ad = OandaAdapter(OandaClient("tok", "acc", transport=fake), on_cursor=cursors.append)
    ad.connect()
    return ad, fake, cursors


def test_oanda_bracket_sends_one_order_per_leg_with_server_side_sl_tp():
    ad, fake, cursors = oanda()
    assert cursors == ["10"]
    req = BracketRequest("EURUSD-1", "EUR_USD", -1, OrderType.MARKET, 1.10250,
                         [Leg(5000, 1.09700), Leg(5000, None)])
    ad.place_bracket(req)
    ad.place_bracket(req)                                         # idempotent: already working
    posts = [c[2]["order"] for c in fake.calls if c[0] == "POST"]
    assert len(posts) == 2
    assert posts[0]["units"] == "-5000" and posts[0]["type"] == "MARKET" and posts[0]["timeInForce"] == "FOK"
    # market entry: the stop goes as a distance from the actual fill (1.10250 - bid 1.10000)
    assert posts[0]["stopLossOnFill"] == {"distance": "0.00250", "timeInForce": "GTC"}
    assert posts[0]["takeProfitOnFill"]["price"] == "1.09700" and "takeProfitOnFill" not in posts[1]
    assert posts[1]["clientExtensions"]["id"] == "EURUSD-1:L1"
    assert ad.working_brackets() == ["EURUSD-1"]
    ad.modify_stop("EURUSD-1", 1.1)
    puts = [c for c in fake.calls if c[0] == "PUT"]
    assert {p[1] for p in puts} == {"/trades/100/orders", "/trades/101/orders"}
    assert puts[0][2] == {"stopLoss": {"price": "1.10000", "timeInForce": "GTC"}}


def test_oanda_fills_parse_entries_stops_targets_and_broker_pnl():
    ad, fake, cursors = oanda()
    ext0, ext1 = {"id": "c:L0"}, {"id": "c:L1"}
    t = "2026-03-03T14:15:00.123456789Z"
    fake.txns = [
        {"id": "11", "type": "ORDER_FILL", "time": t, "reason": "MARKET_ORDER", "commission": "0",
         "tradeOpened": {"tradeID": "7", "units": "1000", "price": "1.10010", "clientExtensions": ext0}},
        {"id": "12", "type": "ORDER_FILL", "time": t, "reason": "MARKET_ORDER", "commission": "0",
         "tradeOpened": {"tradeID": "8", "units": "1000", "price": "1.10030", "clientExtensions": ext1}},
        {"id": "13", "type": "ORDER_FILL", "time": t, "reason": "STOP_LOSS_ORDER",
         "tradesClosed": [{"tradeID": "7", "units": "-1000", "price": "1.09900", "realizedPL": "-0.85",
                           "financing": "-0.01"}]},
        {"id": "14", "type": "DAILY_FINANCING", "time": t},
    ]
    fills = ad.poll_fills()
    assert [f.kind for f in fills] == [FillKind.ENTRY, FillKind.STOP]
    assert fills[0].qty == 2000 and fills[0].price == pytest.approx(1.1002)   # merged legs
    assert fills[1].leg == 0 and fills[1].realized_pnl == pytest.approx(-0.86)
    assert fills[0].ts == datetime(2026, 3, 3, 14, 15, 0, 123456, tzinfo=timezone.utc)
    assert cursors[-1] == "13"


def test_oanda_needs_credentials_and_reports_errors(monkeypatch):
    monkeypatch.delenv("OANDA_API_TOKEN", raising=False)
    monkeypatch.delenv("OANDA_ACCOUNT_ID", raising=False)
    with pytest.raises(BrokerError):
        OandaClient()
    c = OandaClient("tok", "acc", transport=lambda *a: (400, {"errorMessage": "UNITS_INVALID"}))
    with pytest.raises(BrokerError, match="UNITS_INVALID"):
        c.request("GET", "/v3/accounts/{acct}/summary")


def test_run_forex_bot_refuses_live_without_confirmation(monkeypatch, tmp_path):
    import run_forex_bot
    monkeypatch.delenv("QL_CONFIRM_LIVE", raising=False)
    assert run_forex_bot.main(["--live", "--broker", "oanda", "--db", str(tmp_path / "f.db")]) == 2


def test_run_forex_bot_paper_multi_pair(tmp_path):
    import run_forex_bot
    db = tmp_path / "forex_state.db"
    assert run_forex_bot.main(["--pairs", "EUR_USD,GBP_USD", "--days", "8", "--db", str(db)]) == 0
    s = StateStore(db, "EUR_USD")
    assert s.get("fsm_state") == "stopped" and s.for_bot("GBP_USD").get("fsm_state") == "stopped"


def test_oanda_refuses_bracket_priced_off_a_different_market():
    """The 2026-12-02 practice run: the bot replayed synthetic January bars
    (EUR/USD near 1.10) into a live account trading near 1.16, so the short's
    stop sat below the live price and OANDA said STOP_LOSS_ON_FILL_LOSS.
    The pre-trade check now catches this before anything is sent."""
    ad, fake, _ = oanda()
    fake.bid, fake.ask = 1.16000, 1.16012
    req = BracketRequest("EURUSD-9", "EUR_USD", -1, OrderType.MARKET, 1.10250, [Leg(5000, 1.09700)],
                         ref_price=1.10000)
    with pytest.raises(BrokerError, match="price check failed"):
        ad.place_bracket(req)
    assert not [c for c in fake.calls if c[0] == "POST"]


def test_oanda_small_drift_is_fine_and_stop_follows_the_fill():
    ad, fake, _ = oanda()
    fake.bid, fake.ask = 1.10010, 1.10026          # 1 pip of drift, stop is 25 pips away
    ad.place_bracket(BracketRequest("EURUSD-2", "EUR_USD", -1, OrderType.MARKET, 1.10250,
                                    [Leg(5000, 1.09700)], ref_price=1.10000))
    post = [c[2]["order"] for c in fake.calls if c[0] == "POST"][0]
    assert post["stopLossOnFill"]["distance"] == "0.00250"


def test_run_forex_bot_refuses_real_broker_on_synthetic_data(tmp_path, monkeypatch):
    import run_forex_bot
    monkeypatch.setenv("OANDA_API_TOKEN", "tok")
    monkeypatch.setenv("OANDA_ACCOUNT_ID", "acc")
    assert run_forex_bot.main(["--broker", "oanda", "--data", "synthetic",
                               "--db", str(tmp_path / "f.db")]) == 2


class LiveOanda(FakeOanda):
    """Fake OANDA whose candles follow a clock, like the real API: only
    candles whose close time has passed are marked complete."""

    def __init__(self, clock):
        super().__init__()
        self.clock = clock

    def __call__(self, method, url, headers, body):
        if "/v3/instruments/" in url:
            from datetime import timedelta
            now = self.clock()
            end = now.replace(minute=now.minute - now.minute % 15, second=0, microsecond=0)
            out = []
            for k in range(3, -1, -1):                       # 3 complete + the forming one
                start = end - timedelta(minutes=15 * k)
                px = 1.16 + 0.0001 * (start.minute / 15)
                q = {"o": f"{px:.5f}", "h": f"{px + 0.0003:.5f}", "l": f"{px - 0.0003:.5f}", "c": f"{px:.5f}"}
                out.append({"time": start.strftime("%Y-%m-%dT%H:%M:%S.000000000Z"), "complete": k > 0,
                            "volume": 10, "bid": q, "ask": q})
            return 200, {"granularity": "M15", "candles": out}
        return super().__call__(method, url, headers, body)


def test_live_loop_logs_every_new_oanda_candle():
    """The 2026-12-02 practice run looked silent after start-up. This drives
    the real feed + bot loop for one simulated hour against a clocked fake
    OANDA and checks a 'bar' line is logged for each new 15-minute candle."""
    from datetime import timedelta
    from quant_lab.core.live import run_together
    from quant_lab.forex.execution.oanda import OandaCandleFeed
    t = [datetime(2026, 12, 2, 20, 14, 11, tzinfo=timezone.utc)]
    fake = LiveOanda(lambda: t[0])
    client = OandaClient("tok", "acc", transport=fake)
    ad = OandaAdapter(client)
    feed = OandaCandleFeed(client, "EUR_USD", "M15", warmup_count=3, clock=lambda: t[0])
    bot, _ = build_forex_bot(LondonNYBreakout(), get_pair("EUR_USD"), broker=ad, db_path=":memory:",
                             max_bar_age=timedelta(minutes=30), log_bars=True)

    def sleep(sec):
        t[0] += timedelta(seconds=30)
    run_together([(bot, feed)], sleep=sleep, max_loops=200)
    bars = [e["data"]["ts"] for e in bot.store.events("bar")]
    assert bars[:4] == ["2026-12-02T20:15:00+00:00", "2026-12-02T20:30:00+00:00",
                        "2026-12-02T20:45:00+00:00", "2026-12-02T21:00:00+00:00"]
    assert bot.store.events("listening")[0]["data"]["next_bar_due"] == "2026-12-02T20:15:00+00:00"
    assert not bot.store.events("feed_error") and not bot.store.events("stale_bar")


def test_feed_errors_are_logged_not_silent():
    from quant_lab.forex.execution.oanda import OandaCandleFeed
    client = OandaClient("tok", "acc", transport=lambda *a: (503, {"errorMessage": "down"}))
    feed = OandaCandleFeed(client, "EUR_USD", clock=lambda: datetime(2026, 12, 2, 20, 20, tzinfo=timezone.utc))
    bot, _ = build_forex_bot(LondonNYBreakout(), get_pair("EUR_USD"), db_path=":memory:")
    assert feed.next_bar() is None
    bot.watch_feed(feed)
    assert "down" in bot.store.events("feed_error")[0]["data"]["error"]
    assert bot.store.events("feed_stale")


def test_ctrl_c_stops_cleanly_so_restart_is_not_a_crash():
    from quant_lab.core.live import DataFeed

    class Interrupt(DataFeed):
        def next_bar(self):
            raise KeyboardInterrupt

    bot, _ = build_forex_bot(LondonNYBreakout(), get_pair("EUR_USD"), db_path=":memory:")
    bot.run(Interrupt())
    assert bot.store.get("fsm_state") == "stopped"
    assert bot.store.events("transition")[-1]["data"]["reason"] == "stopped by user (Ctrl+C)"
