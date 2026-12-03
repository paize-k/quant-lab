#!/usr/bin/env python
"""Run the spot forex bot (one or more pairs, shared exposure cap).

Paper trading on synthetic data (no account needed, the default):

    python run_forex_bot.py --pairs EUR_USD,GBP_USD --strategy hybrid

Paper trading on *live* OANDA prices (orders are simulated, nothing is sent):

    copy .env.example to .env and fill in OANDA_API_TOKEN and OANDA_ACCOUNT_ID
    (or set them in the terminal: set OANDA_API_TOKEN=... on Windows)
    python run_forex_bot.py --pairs EUR_USD --data oanda

Orders on your OANDA **practice** account (always on live OANDA candles):

    python run_forex_bot.py --pairs EUR_USD --broker oanda

The live (real money) server needs --live *and* QL_CONFIRM_LIVE=yes.
Emergency stop for every pair: add --kill.

Donchian trend bot with macro filters (Milestone 5), on the 7 majors, H4
candles, its own database (forex_donchian.db on the practice account) and its
own OANDA practice sub-account (OANDA_DONCHIAN_ACCOUNT_ID in .env), so it never
touches the EUR_USD hybrid bot's positions:

    python fetch_macro_data.py        # once, then daily (refresh_macro.bat)
    python run_forex_bot.py --strategy donchian --pairs EUR_USD,GBP_USD,AUD_USD,USD_JPY,USD_CHF,USD_CAD,EUR_JPY --broker oanda

Before each entry it checks the carry, dollar-index, COT and news filters
(choose with --macro, e.g. --macro carry; --macro none turns them off).
Every vetoed entry is logged as a ``macro_block`` event with its reason.

State is kept per mode so results never mix: forex_state.db (OANDA practice),
forex_live.db (OANDA live), forex_paper.db (paper on live OANDA prices) and
forex_synthetic.db (synthetic replays); donchian uses forex_donchian*.db
instead. --db overrides it. Alerts go to the webhook URL in the
environment variable named by --webhook-env (default QL_WEBHOOK_URL).

Telegram trade alerts (to copy trades by hand): put TELEGRAM_BOT_TOKEN and
TELEGRAM_CHAT_ID in .env (setup: docs/theory/telegram-alerts.md), check them
with --telegram-test, and every bot then sends new trades, fills, stop moves
and closes to that chat. --no-telegram turns it off for one run.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd  # noqa: E402

from quant_lab.core.env import load_env  # noqa: E402
from quant_lab.core.live import HookedFeed, ReplayFeed, StateStore, run_together  # noqa: E402
from quant_lab.forex.config import get_pair  # noqa: E402
from quant_lab.forex.data.oanda import GRANULARITY  # noqa: E402
from quant_lab.forex.execution import build_forex_bot  # noqa: E402
from quant_lab.forex.strategies import (  # noqa: E402
    AsianRangeReversion, DonchianTrend, ForexHybrid, LondonNYBreakout, MTFTrendPullback,
)

# Where each mode keeps its state, and the tag written on its orders and trades.
MODES = {  # (broker, data, live) -> (database, source)
    ("oanda", "oanda", False): ("forex_state.db", "oanda-practice"),
    ("oanda", "oanda", True): ("forex_live.db", "oanda-live"),
    ("paper", "oanda", False): ("forex_paper.db", "paper-oanda-prices"),
    ("paper", "synthetic", False): ("forex_synthetic.db", "paper-synthetic"),
}

STRATEGIES = {"hybrid": ForexHybrid, "breakout": LondonNYBreakout, "pullback": MTFTrendPullback,
              "asian": AsianRangeReversion, "donchian": DonchianTrend}
# Settings per strategy when the bot runs it. Donchian: the setting walk-forward
# picked last in macro_lab.py (55-bar 4H breakout, 3 ATR stop).
BOT_PARAMS = {"donchian": {"entry_channel": 55, "atr_stop": 3.0, "signal_minutes": 240}}
# Per-strategy defaults: (granularity, warm-up bars, macro filters, account id env var)
DEFAULTS = {"donchian": ("H4", 600, "carry,dxy,cot,events", "OANDA_DONCHIAN_ACCOUNT_ID")}
FALLBACK = ("M15", 500, "none", "OANDA_ACCOUNT_ID")


def default_db(strategy: str, mode_db: str) -> str:
    """Donchian keeps its own files next to the hybrid bot's:
    forex_donchian.db (practice), forex_donchian_paper.db, ..._live.db, ..._synthetic.db."""
    if strategy != "donchian":
        return mode_db
    return "forex_donchian.db" if mode_db == "forex_state.db" else mode_db.replace("forex_", "forex_donchian_", 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default="EUR_USD")
    ap.add_argument("--strategy", default="hybrid", choices=sorted(STRATEGIES))
    ap.add_argument("--broker", default="paper", choices=["paper", "oanda"])
    ap.add_argument("--data", default=None, choices=["synthetic", "oanda"],
                    help="paper only: 'synthetic' (default) or 'oanda' (live candles). "
                         "--broker oanda always uses live OANDA candles.")
    ap.add_argument("--live", action="store_true", help="OANDA live server (real money)")
    ap.add_argument("--granularity", default=None, help="default M15 (H4 for donchian)")
    ap.add_argument("--days", type=int, default=30, help="synthetic days to replay")
    ap.add_argument("--warmup-bars", type=int, default=None, help="default 500 (600 for donchian)")
    ap.add_argument("--balance", type=float, default=100_000.0, help="paper starting balance")
    ap.add_argument("--db", default=None, help="state file (default depends on the mode, see above)")
    ap.add_argument("--macro", default=None,
                    help="macro filters checked before each entry: comma list of carry,dxy,cot,events, "
                         "or none (default: all four for donchian, none otherwise)")
    ap.add_argument("--macro-dir", default=str(Path(__file__).resolve().parent / "data" / "macro"))
    ap.add_argument("--account-env", default=None,
                    help="name of the .env variable holding the OANDA account id "
                         "(default OANDA_ACCOUNT_ID; OANDA_DONCHIAN_ACCOUNT_ID for donchian)")
    ap.add_argument("--webhook-env", default="QL_WEBHOOK_URL")
    ap.add_argument("--kill", action="store_true", help="flatten, cancel and halt every pair, then exit")
    ap.add_argument("--telegram-test", action="store_true",
                    help="send one test message to the Telegram chat in .env, then exit")
    ap.add_argument("--no-telegram", action="store_true", help="no Telegram alerts this run")
    a = ap.parse_args(argv)
    load_env()  # secrets from .env (see .env.example); terminal values win
    gran0, warm0, macro0, acct0 = DEFAULTS.get(a.strategy, FALLBACK)
    a.granularity = a.granularity or gran0
    a.warmup_bars = a.warmup_bars if a.warmup_bars is not None else warm0
    macro_names = [m.strip() for m in (a.macro or macro0).split(",") if m.strip() and m.strip() != "none"]
    account_env = a.account_env or acct0
    if a.telegram_test:
        return telegram_test()

    # A real account must trade on real, current prices. Replaying synthetic
    # bars into OANDA sends orders priced off a made-up market.
    if a.broker == "oanda" and a.data == "synthetic":
        print("--broker oanda trades on live OANDA candles; --data synthetic is for paper only.",
              file=sys.stderr)
        return 2
    a.data = a.data or ("oanda" if a.broker == "oanda" else "synthetic")
    bar_len = pd.Timedelta(GRANULARITY[a.granularity]).to_pytimedelta()

    if a.live and os.environ.get("QL_CONFIRM_LIVE") != "yes":
        print("Refusing the live server: set QL_CONFIRM_LIVE=yes to confirm real-money trading.",
              file=sys.stderr)
        return 2
    if a.live and a.broker != "oanda":
        print("--live needs --broker oanda.", file=sys.stderr)
        return 2
    mode_db, source = MODES[(a.broker, a.data, a.live)]
    a.db = a.db or default_db(a.strategy, mode_db)
    client = None
    if a.broker == "oanda" or a.data == "oanda":
        from quant_lab.forex.execution.oanda import OandaClient
        account = os.environ.get(account_env)
        if a.broker == "oanda" and not account:
            print(f"Set {account_env} in .env to the OANDA account this bot should trade. Use a separate "
                  f"practice sub-account so it can't net against another bot's positions "
                  f"(or pass --account-env OANDA_ACCOUNT_ID to share the main one).", file=sys.stderr)
            return 2
        client = OandaClient(account_id=account or None, live=a.live)

    store = StateStore(a.db, "forex", source)
    webhook = os.environ.get(a.webhook_env)
    notifier = None if (a.no_telegram or a.kill) else _telegram(a)
    runs = []
    for sym in [s.strip().upper() for s in a.pairs.split(",") if s.strip()]:
        pair = get_pair(sym)
        strat_cls = STRATEGIES[a.strategy]
        params = dict(BOT_PARAMS.get(a.strategy, {}))
        if "pair" in strat_cls.default_params:
            params["pair"] = sym
        strat = strat_cls(**params)
        macro = None
        if macro_names:
            from quant_lab.forex.macro import MacroFiltered
            from quant_lab.forex.macro.live import LiveMacro
            log = store.for_bot(sym)
            macro = LiveMacro(Path(a.macro_dir), macro_names,
                              on_warning=lambda m, st=log: (st.log_event("macro_warning", "warning", message=m),
                                                            print(f"{st.bot}: {m}", file=sys.stderr)))
            strat = MacroFiltered(strat, macro, pair=sym,
                                  on_block=lambda d, st=log: _macro_block(st, notifier, d))
            log.log_event("macro_filters", "info", enabled=macro_names, active=macro.describe(),
                          macro_dir=a.macro_dir)
            print(f"{sym}: macro filters active: {macro.describe()}", file=sys.stderr)
        broker = None
        if a.broker == "oanda":
            from quant_lab.forex.execution.oanda import OandaAdapter
            bot_store = store.for_bot(sym)
            broker = OandaAdapter(client, bot_store.get("oanda_cursor"),
                                  on_cursor=lambda c, s=bot_store: s.set(oanda_cursor=c))
        elif a.data == "oanda":
            # Paper orders on live prices: keep the simulated account between runs.
            from quant_lab.core.live import PaperBroker
            from quant_lab.forex.config.risk import ForexRiskLimits
            from quant_lab.forex.execution import forex_model
            broker = PaperBroker(forex_model(pair, ForexRiskLimits()), a.balance, pair.account_currency,
                                 state_path=Path(a.db).with_name(f"{Path(a.db).stem}_{sym}_paper.json"))
        bot, broker = build_forex_bot(strat, pair, broker=broker, db_path=store,
                                      initial_balance=a.balance, webhook_url=webhook, notifier=notifier,
                                      max_bar_age=2 * bar_len if a.data == "oanda" else None,
                                      log_bars=a.data == "oanda", source=source)
        if a.kill:
            bot.start()
            bot.kill_switch("manual kill switch")
            continue
        bot.report("run_config", source=source, broker=a.broker, data=a.data, strategy=a.strategy,
                   granularity=a.granularity, db=a.db, macro=macro_names)
        hooks = [broker.on_bar] if hasattr(broker, "on_bar") else []
        if macro is not None:
            hooks.append(macro.on_bar)
        if a.data == "oanda":
            from quant_lab.forex.execution.oanda import OandaCandleFeed
            feed = HookedFeed(OandaCandleFeed(client, sym, a.granularity, a.warmup_bars), hooks)
        else:
            from quant_lab.core.data import bars_from_dataframe
            from quant_lab.forex.data import add_modeled_spread
            from quant_lab.forex.data.synthetic import synthetic_fx
            df = add_modeled_spread(synthetic_fx(pair, days=a.days), pair)
            bars = list(bars_from_dataframe(df, symbol=sym, tz="UTC"))
            feed = ReplayFeed(bars, warmup_bars=min(a.warmup_bars, len(bars) // 4), hooks=hooks)
        runs.append((bot, feed))
    if a.kill:
        return 0
    if notifier is not None:
        notifier.send(f"Bot started: {a.strategy} {a.granularity} on {', '.join(b.cfg.symbol for b, _ in runs)} "
                      f"({source}). Trade alerts follow.")
    try:
        run_together(runs)
    finally:
        if notifier is not None:
            notifier.send(f"Bot stopped: {a.strategy} {a.granularity}. Open trades keep their stops.")
            notifier.close(timeout=10)
    for bot, _ in runs:
        t = bot.store.trades()
        print(f"{bot.cfg.symbol}: {len(t)} trades, net P&L {sum(x['net_pnl'] for x in t):,.2f}, "
              f"state {bot.fsm.state.value}", file=sys.stderr)
    print(f"database {a.db}", file=sys.stderr)
    return 0


def _macro_block(store, notifier, details) -> None:
    store.log_event("macro_block", "info", **details)
    if notifier is not None:
        notifier.notify(store.bot, "macro_block", "info", details)


def _telegram(a):
    """A TelegramNotifier from .env, or None (with a hint if half set up)."""
    from quant_lab.core.live.telegram import TelegramNotifier
    n = TelegramNotifier.from_env(label=f"{a.strategy} {a.granularity}")
    if n is None and (os.environ.get("TELEGRAM_BOT_TOKEN") or os.environ.get("TELEGRAM_CHAT_ID")):
        print("Telegram alerts off: set both TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env.", file=sys.stderr)
    elif n is not None:
        print("Telegram alerts on" + (" (blocked signals too)" if n.send_blocked else ""), file=sys.stderr)
    return n


def telegram_test() -> int:
    from quant_lab.core.live.telegram import TelegramNotifier, find_chat_ids
    token = (os.environ.get("TELEGRAM_BOT_TOKEN") or "").strip()
    if not token:
        print("Put TELEGRAM_BOT_TOKEN=... (from @BotFather) in .env first.", file=sys.stderr)
        return 2
    if not (os.environ.get("TELEGRAM_CHAT_ID") or "").strip():
        chats, err = find_chat_ids(token)
        if err:
            print(f"Could not read updates: {err}", file=sys.stderr)
            return 1
        if not chats:
            print("No chat found. Open your bot in Telegram, press Start (or send it any message), "
                  "then run this again.", file=sys.stderr)
            return 1
        print("Chats that messaged your bot (put the right id in .env as TELEGRAM_CHAT_ID):")
        for cid, name in chats:
            print(f"  TELEGRAM_CHAT_ID={cid}    ({name})")
        return 0
    n = TelegramNotifier.from_env(threaded=False)
    ok, why = n.send_now("Quant Lab test: Telegram alerts are working.")
    print("Test message sent. Check Telegram." if ok else f"Test message failed: {why}",
          file=sys.stderr if not ok else sys.stdout)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
