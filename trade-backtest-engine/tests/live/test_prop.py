import io
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

from quant_lab.core.live.prop import (
    NewsBook, PropDesk, PropLedger, PropRules, currencies, open_risk, size_copy,
)
from quant_lab.core.live.telegram import TelegramNotifier

NY = ZoneInfo("America/New_York")
UTC = timezone.utc
TUESDAY = datetime(2026, 12, 8, 15, 0, tzinfo=UTC)     # 10:00 New York


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


def desk(tmp_path, clock=None, news_rows=(), **rules):
    cal = tmp_path / "calendar.csv"
    cal.write_text("ts_utc,currency,name,impact\n" + "".join(
        f"{ts:%Y-%m-%dT%H:%M:%SZ},{c},{n},high\n" for ts, c, n in news_rows))
    return PropDesk(PropRules(**rules), PropLedger(tmp_path / "ledger.db"), "donchian H4",
                    NewsBook([cal]), clock=clock or Clock(TUESDAY))


def eurusd(cid="c1", side=1, qty=250_000, risk=500.0, entry=1.08500, stop=1.08300, legs=None):
    return {"client_id": cid, "symbol": "EUR_USD", "side": side, "qty": qty, "order_type": "market",
            "entry": entry, "stop": stop, "legs": legs or [[qty, None]], "risk_money": risk,
            "balance": 100_000.0, "risk_pct": 0.5, "pip_size": 0.0001}


# ------------------------------------------------------------ sizing maths
def test_lots_for_eurusd_aim_at_target_and_round_down():
    # 500 / 250,000 = $0.002 per unit -> $200 per lot, +10% buffer = $220 per lot
    s = size_copy(PropRules(), "EUR_USD", 250_000, 500.0, asset_room=25, daily_room=75, open_lots=0)
    assert not s.skip
    assert s.per_lot == pytest.approx(220.0)
    assert s.lots == pytest.approx(0.07)            # 17.5 / 220 = 0.0795 -> 0.07
    assert s.risk == pytest.approx(15.40)


def test_stop_too_wide_for_min_lot_is_skipped():
    # $3,000 per lot at the stop -> 0.01 lots loses $33 with the buffer: over $25
    s = size_copy(PropRules(), "EUR_USD", 100_000, 3_000.0, asset_room=25, daily_room=75, open_lots=0)
    assert s.skip and "stop too wide" in s.reason and "$33.00" in s.reason


def test_min_lot_above_target_but_inside_limit_is_allowed_with_note():
    # $2,000 per lot -> 0.01 lot = $22 with the buffer: above 17.50, under 25
    s = size_copy(PropRules(), "EUR_USD", 100_000, 2_000.0, asset_room=25, daily_room=75, open_lots=0)
    assert not s.skip and s.lots == pytest.approx(0.01) and "above the $17.50 target" in s.notes[0]


def test_index_uses_contract_size_and_lot_cap():
    r = PropRules(contract_sizes={"NAS100_USD": 1.0})
    s = size_copy(r, "NAS100_USD", 10, 500.0, asset_room=25, daily_room=75, open_lots=0)  # $50/unit
    assert s.per_lot == pytest.approx(55.0) and s.lots == pytest.approx(0.31)
    s = size_copy(r, "NAS100_USD", 10, 500.0, asset_room=25, daily_room=75, open_lots=1.10)
    assert s.lots == pytest.approx(0.15) and "open limit" in s.notes[0]
    s = size_copy(r, "NAS100_USD", 10, 500.0, asset_room=25, daily_room=75, open_lots=1.25)
    assert s.skip and "already open" in s.reason


def test_daily_room_shrinks_size_then_skips():
    s = size_copy(PropRules(), "EUR_USD", 250_000, 500.0, asset_room=25, daily_room=10, open_lots=0)
    assert s.lots == pytest.approx(0.04)
    s = size_copy(PropRules(), "EUR_USD", 250_000, 500.0, asset_room=25, daily_room=1, open_lots=0)
    assert s.skip and "daily loss room" in s.reason


def test_rules_from_env_accept_percent_and_dollars():
    r = PropRules.from_env({"PROP_BALANCE": "5,000", "PROP_DAILY_LOSS": "4%", "PROP_MAX_ASSET_LOSS": "50",
                            "PROP_TARGET_RISK": "1%", "PROP_CONTRACT_SIZES": "NAS100_USD=10",
                            "PROP_FRIDAY_ALERTS_NY": "13:30"})
    assert (r.balance, r.daily_loss, r.max_asset_loss, r.target_risk) == (5000, 200, 50, 50)
    assert r.max_drawdown == 250 and r.contract_size("NAS100_USD") == 10
    assert r.contract_size("USD_JPY") == 100_000 and r.friday_alerts_ny[0].hour == 13
    assert PropRules.from_env({}) is None
    with pytest.raises(ValueError):
        PropRules.from_env({"PROP_BALANCE": "2500", "PROP_TARGET_RISK": "30"})


def test_trading_day_starts_at_17_new_york():
    r = PropRules()
    assert r.trading_day_start(TUESDAY) == datetime(2026, 12, 7, 22, 0, tzinfo=UTC)   # Mon 17:00 NY
    late = datetime(2026, 12, 8, 23, 0, tzinfo=UTC)                                  # Tue 18:00 NY
    assert r.trading_day_start(late) == datetime(2026, 12, 8, 22, 0, tzinfo=UTC)


def test_currencies_for_news():
    assert currencies("EUR_USD") == ["EUR", "USD"]
    assert currencies("NAS100_USD") == ["USD"] and currencies("XAU_USD") == ["USD"]


# ------------------------------------------------------------ tally
def test_tally_follows_open_risk_closed_pnl_and_stop_moves(tmp_path):
    d = desk(tmp_path)
    d.on_new_trade("EUR_USD", eurusd())
    t = d.tally("EUR_USD", 1)
    assert t.open_risk == pytest.approx(15.40) and t.daily_room == pytest.approx(75 - 15.40)
    assert t.asset_room == pytest.approx(25 - 15.40) and t.open_lots == pytest.approx(0.07)
    d.on_fill({"client_id": "c1", "price": 1.08500})
    d.on_stop("EUR_USD", 1.08500)                 # breakeven: nothing left at risk
    assert d.tally().open_risk == 0
    lines = d.on_closed({"client_id": "c1", "qty": 250_000, "net_pnl": -500.0})
    assert "about -14.00" in lines[0]
    t = d.tally()
    assert t.realized_today == pytest.approx(-14.0)     # -500 x 7,000 / 250,000
    assert t.daily_room == pytest.approx(61.0) and t.dd_room == pytest.approx(111.0)


def test_losing_close_then_same_direction_reentry_counts(tmp_path):
    clock = Clock(TUESDAY)
    d = desk(tmp_path, clock)
    d.on_new_trade("EUR_USD", eurusd("c1"))
    d.on_fill({"client_id": "c1", "price": 1.085})
    d.on_closed({"client_id": "c1", "qty": 250_000, "net_pnl": -500.0})      # copy lost $14
    clock.t = TUESDAY + timedelta(minutes=5)
    lines = d.on_new_trade("EUR_USD", eurusd("c2"))
    assert any("re-entry within 10 min" in x for x in lines)
    assert d.ledger.get("c2")["lots"] == pytest.approx(0.05)    # 25 - 14 = 11 room -> 0.05 lots
    clock.t = TUESDAY + timedelta(minutes=30)
    d.on_new_trade("EUR_USD", eurusd("c3", side=-1, entry=1.085, stop=1.087))
    # other direction: the loss is not added, only c2's open $11 counts -> 14 room -> 0.06 lots
    assert d.ledger.get("c3")["lots"] == pytest.approx(0.06)


def test_skipped_trade_stays_out_of_the_tally(tmp_path):
    d = desk(tmp_path)
    lines = d.on_new_trade("EUR_USD", eurusd(qty=100_000, risk=3_000.0))
    assert any(x.startswith("SKIP SUGGESTED") for x in lines)
    assert d.tally().open_risk == 0
    assert d.on_fill({"client_id": "c1", "price": 1.085}) == ["(prop copy: skipped)"]
    assert "skipped" in d.on_closed({"client_id": "c1", "qty": 100_000, "net_pnl": -3000})[0]
    assert d.tally().realized_today == 0


# ------------------------------------------------------------ news and Friday
def test_entry_inside_news_window_is_flagged(tmp_path):
    d = desk(tmp_path, news_rows=[(TUESDAY + timedelta(minutes=3), "USD", "CPI")])
    lines = d.on_new_trade("EUR_USD", eurusd())
    assert any(x.startswith("NEWS WINDOW: USD CPI") and "This entry" in x for x in lines), lines
    (tmp_path / "jpy").mkdir()
    d2 = desk(tmp_path / "jpy", news_rows=[(TUESDAY + timedelta(minutes=3), "JPY", "BoJ")])
    assert not any("NEWS" in x for x in d2.on_new_trade("EUR_USD", eurusd()))


def test_news_soon_and_reminder_for_open_copy(tmp_path):
    ev = TUESDAY + timedelta(minutes=20)
    clock = Clock(TUESDAY)
    d = desk(tmp_path, clock, news_rows=[(ev, "USD", "FOMC decision")])
    lines = d.on_new_trade("EUR_USD", eurusd())
    assert any(x.startswith("News soon: USD FOMC") for x in lines)
    sent = []
    d.tick(sent.append)
    d.tick(sent.append)                         # once per event
    assert len(sent) == 1 and "NEWS AHEAD" in sent[0] and "15:15 UTC" in sent[0]


def test_missing_calendar_says_news_check_is_off(tmp_path):
    d = PropDesk(PropRules(), PropLedger(tmp_path / "l.db"), "x", NewsBook([tmp_path / "none.csv"]),
                 clock=Clock(TUESDAY))
    assert any("News check off" in x for x in d.on_new_trade("EUR_USD", eurusd()))


def test_friday_reminder_and_weekend_flag(tmp_path):
    fri = datetime(2026, 12, 11, 14, 5, tzinfo=NY).astimezone(UTC)
    clock = Clock(fri)
    d = desk(tmp_path, clock)
    lines = d.on_new_trade("EUR_USD", eurusd())
    assert any(x.startswith("FRIDAY: no weekend holds") for x in lines)
    sent = []
    d.tick(sent.append)
    d.tick(sent.append)
    assert len(sent) == 1 and sent[0].startswith("FRIDAY CLOSE") and "EUR_USD 0.07 lots" in sent[0]
    other = PropDesk(d.rules, d.ledger, "orb M5", None, clock=clock)   # no copies from that bot
    quiet = []
    other.tick(quiet.append)
    assert quiet == []


# ------------------------------------------------------------ Telegram wiring
def test_telegram_alerts_carry_prop_lines(tmp_path):
    texts = []
    d = desk(tmp_path)
    n = TelegramNotifier("1:tok", "42", threaded=False, sleep=lambda s: None, err=io.StringIO(),
                         post=lambda url, body: (texts.append(__import__("json").loads(body)["text"]),
                                                 (200, {"ok": True}))[1], prop=d)
    n.notify("EUR_USD", "bracket_sent", "info", eurusd(legs=[[125_000, 1.0870], [125_000, 1.0890]]))
    t = texts[-1]
    for part in ("NEW TRADE: BUY EUR_USD", "--- Alpha Direct $2,500 (EURUSD) ---", "Lots: 0.07 -> about $15.40",
                 "Place ONE order", "Per-asset room on EUR_USD: $9.60 of $25", "Room left: daily $59.60 of $75",
                 "no tested edge"):
        assert part in t, (part, t)
    n.notify("EUR_USD", "fill", "info", {"client_id": "c1", "kind": "entry", "side": 1, "price": 1.085,
                                         "qty": 250_000, "symbol": "EUR_USD"})
    assert "Prop copy: 0.07 lots" in texts[-1]
    n.notify("EUR_USD", "trade_closed", "info", {"client_id": "c1", "symbol": "EUR_USD", "side": 1,
                                                 "qty": 250_000, "net_pnl": 1000.0, "reason": "target",
                                                 "entry_price": 1.085, "exit_price": 1.089, "risk_money": 500})
    assert "Prop copy (0.07 lots): about +28.00" in texts[-1]


def test_prop_failure_never_loses_the_alert(tmp_path):
    class Broken:
        def on_new_trade(self, *a):
            raise RuntimeError("boom")
    texts, err = [], io.StringIO()
    n = TelegramNotifier("1:tok", "42", threaded=False, sleep=lambda s: None, err=err,
                         post=lambda url, body: (texts.append(body), (200, {"ok": True}))[1], prop=Broken())
    n.notify("EUR_USD", "bracket_sent", "info", eurusd())
    assert b"NEW TRADE" in texts[0] and b"unavailable" in texts[0] and "boom" in err.getvalue()


def test_open_risk_is_zero_past_breakeven():
    row = {"lots": 0.1, "entry": 1.1, "stop": 1.101, "side": 1, "money_per_price": 100_000 * 1.1}
    assert open_risk(row) == 0
    row["stop"] = 1.099
    assert open_risk(row) == pytest.approx(11.0)
