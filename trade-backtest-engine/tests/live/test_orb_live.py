"""The ORB paper bot: live replay matches the backtest, restarts don't
double-trade, runner and dashboard defaults, index alerts, the paper log."""

from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

import orb_compare
import run_forex_bot
from quant_lab.core.data import bars_from_dataframe
from quant_lab.core.live import ReplayFeed, StateStore
from quant_lab.forex.config import get_pair
from quant_lab.forex.data import add_modeled_spread
from quant_lab.forex.engine import run_backtest
from quant_lab.forex.execution import build_forex_bot
from quant_lab.forex.strategies.orb import OpeningRangeBreakout
from quant_lab.research import search_log as S

NY = ZoneInfo("America/New_York")
FROZEN = run_forex_bot.ORB_FROZEN


def index_bars(sym="NAS100_USD", days=40, seed=1, start=18_000.0, vol=9.0):
    """Random-walk 5-minute candles 08:00-17:00 New York on weekdays (close-labelled),
    with index-sized moves, so the strategy sees realistic opening ranges."""
    rng = np.random.default_rng(seed)
    rows, idx, px = [], [], start
    d = date(2025, 1, 6)
    n = 0
    while n < days:
        if d.weekday() < 5:
            t = datetime(d.year, d.month, d.day, 8, 5, tzinfo=NY)
            while t <= datetime(d.year, d.month, d.day, 17, 0, tzinfo=NY):
                o = px
                c = o + rng.normal(0, vol)
                hi, lo = max(o, c) + abs(rng.normal(0, vol / 2)), min(o, c) - abs(rng.normal(0, vol / 2))
                rows.append((o, hi, lo, c))
                idx.append(t.astimezone(timezone.utc))
                px = c
                t += timedelta(minutes=5)
            n += 1
        d += timedelta(days=1)
    df = pd.DataFrame(rows, columns=["open", "high", "low", "close"], index=pd.DatetimeIndex(idx))
    pair = get_pair(sym)
    return list(bars_from_dataframe(add_modeled_spread(df, pair), symbol=sym)), pair


def test_frozen_setting_is_the_one_walk_forward_picked():
    assert FROZEN == {"or_minutes": 15, "mode": "breakout", "stop": "range", "rr": 2.0}
    assert run_forex_bot.STRATEGIES["orb"] is OpeningRangeBreakout


@pytest.mark.parametrize("sym", ["NAS100_USD", "SPX500_USD"])
def test_paper_bot_reproduces_the_backtest(sym):
    data, pair = index_bars(sym, start=18_000.0 if sym == "NAS100_USD" else 5_000.0,
                            vol=9.0 if sym == "NAS100_USD" else 2.5)
    bt = run_backtest(OpeningRangeBreakout(**FROZEN), data, pair)
    bot, broker = build_forex_bot(OpeningRangeBreakout(**FROZEN), pair, db_path=":memory:")
    bot.run(ReplayFeed(data, hooks=[broker.on_bar]))
    live = bot.store.trades()
    assert len(bt.trades) >= 10
    assert [(t.entry_price, t.exit_price, t.exit_reason) for t in bt.trades] == \
           [(t["entry_price"], t["exit_price"], t["exit_reason"]) for t in live]
    assert sum(t.net_pnl for t in bt.trades) == pytest.approx(sum(t["net_pnl"] for t in live))
    for t in bt.trades:                                     # one trade a day, flat by the close
        assert t.entry_ts.astimezone(NY).date() == t.exit_ts.astimezone(NY).date()
        assert "09:45" <= t.entry_ts.astimezone(NY).strftime("%H:%M") <= "12:05"


def test_restart_after_the_entry_does_not_trade_that_day_again():
    data, pair = index_bars(days=25)
    bt = run_backtest(OpeningRangeBreakout(**FROZEN), data, pair)
    last = bt.trades[-1]
    day = last.entry_ts.astimezone(NY).date()
    # restart right after the entry bar: the warm-up includes the signal, so the
    # strategy knows it has traded today and must not enter again
    cut = next(i for i, b in enumerate(data) if b.ts >= last.entry_ts) + 1
    bot, broker = build_forex_bot(OpeningRangeBreakout(**FROZEN), pair, db_path=":memory:")
    bot.run(ReplayFeed(data, warmup_bars=cut, hooks=[broker.on_bar]))
    days = [orb_compare._client_ts(t["client_id"]).astimezone(NY).date() for t in bot.store.trades()]
    assert day not in days


# ------------------------------------------------------------------ runner
def test_runner_defaults_and_refusals(monkeypatch, capsys):
    monkeypatch.setattr(run_forex_bot, "load_env", lambda: None)
    monkeypatch.delenv("OANDA_ORB_ACCOUNT_ID", raising=False)
    assert run_forex_bot.main(["--strategy", "orb", "--broker", "oanda"]) == 2
    assert "OANDA_ORB_ACCOUNT_ID" in capsys.readouterr().err
    assert run_forex_bot.main(["--strategy", "orb", "--pairs", "EUR_USD,NAS100_USD"]) == 2
    assert "not EUR_USD" in capsys.readouterr().err
    assert run_forex_bot.main(["--strategy", "orb", "--granularity", "M15"]) == 2
    assert "5-minute" in capsys.readouterr().err
    assert run_forex_bot.default_db("orb", "forex_state.db") == "forex_orb.db"
    assert run_forex_bot.default_db("orb", "forex_paper.db") == "forex_orb_paper.db"
    assert run_forex_bot.default_db("donchian", "forex_state.db") == "forex_donchian.db"
    assert run_forex_bot.default_db("hybrid", "forex_paper.db") == "forex_paper.db"


def test_runner_paper_synthetic_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr(run_forex_bot, "load_env", lambda: None)
    db = tmp_path / "o.db"
    rc = run_forex_bot.main(["--strategy", "orb", "--days", "20", "--db", str(db), "--no-telegram"])
    assert rc == 0
    for sym in ("NAS100_USD", "SPX500_USD"):              # default pairs, one bot each
        st = StateStore(db, sym)
        cfg = st.events("run_config")[0]["data"]
        assert cfg["strategy"] == "orb" and cfg["granularity"] == "M5"


# --------------------------------------------------------------- dashboard
def test_dashboard_orb_defaults_match_the_script():
    from quant_lab.dashboard.processes import (
        FOREX_DBS, FOREX_STRATEGIES, ORB_PAIRS, STRATEGY_GRANULARITY, forex_command, forex_default_db,
    )
    assert set(FOREX_STRATEGIES) == set(run_forex_bot.STRATEGIES)
    assert ORB_PAIRS == run_forex_bot.DEFAULT_PAIRS["orb"]
    assert STRATEGY_GRANULARITY["orb"] == run_forex_bot.DEFAULTS["orb"][0]
    for (broker, data), mode_db in FOREX_DBS.items():
        assert forex_default_db("orb", broker, data) == run_forex_bot.default_db("orb", mode_db)
    cmd = forex_command(ORB_PAIRS, "orb", broker="oanda")
    args = " ".join(cmd.args)
    assert cmd.db == "forex_orb.db" and cmd.symbols == ["NAS100_USD", "SPX500_USD"]
    assert "--granularity M5" in args and "--strategy orb" in args
    assert forex_command(ORB_PAIRS, "orb", broker="oanda", kill=True).db == "forex_orb.db"
    assert forex_command("DE30_EUR", "hybrid").symbols == ["DE30_EUR"]   # index names are valid pairs now


# ----------------------------------------------------------------- alerts
def test_telegram_index_alert_uses_points_not_lots():
    from quant_lab.core.live.telegram import TelegramNotifier
    n = TelegramNotifier("tok", "1", post=lambda *a, **k: (200, {"ok": True}), threaded=False, label="orb M5")
    msg = n.format("NAS100_USD", "bracket_sent", "info", {
        "side": 1, "qty": 12, "entry": 21000.0, "stop": 20960.0, "order_type": "market",
        "legs": [[12, 21080.0]], "risk_pct": 0.5, "risk_money": 480.0, "balance": 100_000.0, "pip_size": 1.0})
    assert "(40.0 points)" in msg and "lots" not in msg and "2.0R" in msg


# --------------------------------------------------------------- paper log
def test_paper_forward_test_is_logged_without_changing_the_grade(tmp_path):
    log = S.SearchLog()
    log.queue_idea("orb", "ORB", today="2026-12-01")
    with pytest.raises(S.SearchLogError, match="backtest result"):
        log.start_paper("orb", setting="x", instruments="NAS100_USD")
    log.record_result("orb", {"wf_sharpe": 0.83, "deflated_sharpe": 0.52, "pbo": 0.45}, status=S.WEAK,
                      today="2026-12-04")
    log.start_paper("orb", setting="or15 breakout range rr2", instruments="NAS100_USD,SPX500_USD",
                    pr=29, today="2026-12-04")
    assert log.get("orb")["status"] == S.WEAK and [s["id"] for s in log.on_paper()] == ["orb"]
    with pytest.raises(S.SearchLogError, match="already running"):
        log.start_paper("orb", setting="x", instruments="y")
    path = tmp_path / "s.json"
    S.save(log, path)
    assert S.load(path).to_json() == path.read_text(encoding="utf-8")
    log.stop_paper("orb", "done", today="2027-03-04")
    assert log.on_paper() == [] and log.get("orb")["paper"]["until"] == "2027-03-04"
    with pytest.raises(S.SearchLogError, match="no paper test"):
        log.stop_paper("orb")


def test_shipped_log_has_orb_on_paper():
    log = S.load(Path(run_forex_bot.__file__).parent / S.DEFAULT_PATH)
    p = log.get("orb-5m")["paper"]
    assert p["setting"] == "or15 breakout range rr2" and p["instruments"] == "NAS100_USD,SPX500_USD"


# ----------------------------------------------------------- comparison tool
def test_compare_matches_days_and_measures_slippage():
    R = orb_compare.Row
    d1, d2, d3 = date(2027, 1, 4), date(2027, 1, 5), date(2027, 1, 6)
    live = [R(d1, 1, 100.5, 110, 0.9, "target"), R(d2, -1, 200.0, 205, -1.1, "stop")]
    bt = [R(d1, 1, 100.0, 110, 1.0, "target"), R(d2, 1, 199.0, 190, -1.0, "stop"), R(d3, 1, 50, 55, 1.0, "signal")]
    c = orb_compare.compare(live, bt, d1, d3)
    assert (c["same"], c["flipped"], c["live_only"], c["bt_only"]) == (1, 1, 0, 1)
    assert c["slip"] == pytest.approx(0.5)
    assert c["live_r"] == pytest.approx(-0.1) and c["bt_r"] == pytest.approx(1 / 3)
    assert orb_compare._client_ts("NAS100_USD-20270104T144500-12") == datetime(2027, 1, 4, 14, 45, tzinfo=timezone.utc)
