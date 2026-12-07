"""The gold paper bot: live replay matches the backtest, restarts don't
double-trade, runner and dashboard defaults, prop sizing for gold."""

from zoneinfo import ZoneInfo

import pytest

import orb_compare
import run_forex_bot
from quant_lab.core.live import ReplayFeed, StateStore
from quant_lab.core.live.prop import PropRules, size_copy
from quant_lab.forex.engine import run_backtest
from quant_lab.forex.execution import build_forex_bot
from quant_lab.forex.strategies.gold_session import GoldSessionBreakout
from tests.forex.test_gold_session import gold_bars

NY = ZoneInfo("America/New_York")
FROZEN = run_forex_bot.GOLD_FROZEN


def test_frozen_setting_is_the_one_walk_forward_picked():
    assert FROZEN == {"window": "london", "atr_stop": 1.5, "rr": 3.0, "ema": 100}
    assert run_forex_bot.STRATEGIES["gold"] is GoldSessionBreakout


def test_paper_bot_reproduces_the_backtest():
    data, pair = gold_bars(days=120)
    bt = run_backtest(GoldSessionBreakout(**FROZEN), data, pair)
    bot, broker = build_forex_bot(GoldSessionBreakout(**FROZEN), pair, db_path=":memory:")
    bot.run(ReplayFeed(data, hooks=[broker.on_bar]))
    live = bot.store.trades()
    assert len(bt.trades) >= 10
    assert [(t.entry_price, t.exit_price, t.exit_reason) for t in bt.trades] == \
           [(t["entry_price"], t["exit_price"], t["exit_reason"]) for t in live]
    assert sum(t.net_pnl for t in bt.trades) == pytest.approx(sum(t["net_pnl"] for t in live))


def test_restart_after_the_entry_does_not_trade_that_day_again():
    data, pair = gold_bars(days=90)
    bt = run_backtest(GoldSessionBreakout(**FROZEN), data, pair)
    last = bt.trades[-1]
    day = last.entry_ts.astimezone(NY).date()
    cut = next(i for i, b in enumerate(data) if b.ts >= last.entry_ts) + 1
    bot, broker = build_forex_bot(GoldSessionBreakout(**FROZEN), pair, db_path=":memory:")
    bot.run(ReplayFeed(data, warmup_bars=cut, hooks=[broker.on_bar]))
    days = [orb_compare._client_ts(t["client_id"]).astimezone(NY).date() for t in bot.store.trades()]
    assert day not in days


def test_runner_defaults_and_refusals(monkeypatch, capsys):
    monkeypatch.setattr(run_forex_bot, "load_env", lambda: None)
    monkeypatch.delenv("OANDA_GOLD_ACCOUNT_ID", raising=False)
    assert run_forex_bot.main(["--strategy", "gold", "--broker", "oanda"]) == 2
    assert "OANDA_GOLD_ACCOUNT_ID" in capsys.readouterr().err
    assert run_forex_bot.main(["--strategy", "gold", "--pairs", "EUR_USD"]) == 2
    assert "XAU_USD only" in capsys.readouterr().err
    assert run_forex_bot.main(["--strategy", "gold", "--granularity", "M15"]) == 2
    assert "hourly" in capsys.readouterr().err
    assert run_forex_bot.default_db("gold", "forex_state.db") == "forex_gold.db"
    assert run_forex_bot.default_db("gold", "forex_paper.db") == "forex_gold_paper.db"


def test_runner_paper_synthetic_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr(run_forex_bot, "load_env", lambda: None)
    db = tmp_path / "g.db"
    assert run_forex_bot.main(["--strategy", "gold", "--days", "20", "--db", str(db), "--no-telegram"]) == 0
    cfg = StateStore(db, "XAU_USD").events("run_config")[0]["data"]
    assert cfg["strategy"] == "gold" and cfg["granularity"] == "H1"


def test_dashboard_gold_defaults_match_the_script():
    from quant_lab.dashboard.processes import (
        FOREX_DBS, FOREX_STRATEGIES, STRATEGY_GRANULARITY, STRATEGY_PAIRS, forex_command, forex_default_db,
    )
    assert set(FOREX_STRATEGIES) == set(run_forex_bot.STRATEGIES)
    assert STRATEGY_PAIRS["gold"] == run_forex_bot.DEFAULT_PAIRS["gold"]
    assert STRATEGY_GRANULARITY["gold"] == run_forex_bot.DEFAULTS["gold"][0]
    for (broker, data), mode_db in FOREX_DBS.items():
        assert forex_default_db("gold", broker, data) == run_forex_bot.default_db("gold", mode_db)
    cmd = forex_command("XAU_USD", "gold", broker="oanda")
    assert cmd.db == "forex_gold.db" and cmd.symbols == ["XAU_USD"]
    assert "--granularity H1" in " ".join(cmd.args) and "--strategy gold" in " ".join(cmd.args)


def test_prop_sizing_treats_gold_as_100_ounces_a_lot():
    r = PropRules()
    assert r.contract_size("XAU_USD") == 100 and r.mt5_symbol("XAU_USD") == "XAUUSD"
    # bot: 40 oz with a $15 stop = $600 at risk -> 0.01 lot (1 oz) loses $16.50 with the buffer
    s = size_copy(r, "XAU_USD", 40, 600.0, asset_room=25, daily_room=75, open_lots=0)
    assert not s.skip and s.lots == pytest.approx(0.01) and s.per_lot == pytest.approx(1650.0)
    # a $26 stop: even 0.01 lot loses $28.60 -> skip
    s = size_copy(r, "XAU_USD", 40, 40 * 26.0, asset_room=25, daily_room=75, open_lots=0)
    assert s.skip and "stop too wide" in s.reason
    assert PropRules(contract_sizes={"XAU_USD": 10.0}).contract_size("XAU_USD") == 10
