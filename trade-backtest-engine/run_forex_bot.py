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

Opening range breakout (ORB) paper forward test on the Nasdaq 100 and S&P 500
CFDs: 5-minute candles, the frozen setting from orb_lab.py (15-minute opening
range, close outside it after 09:30 New York, stop at the other side, 2R
target, flat by 16:00). Its own database (forex_orb.db) and its own OANDA
practice sub-account (OANDA_ORB_ACCOUNT_ID in .env):

    python run_forex_bot.py --strategy orb --broker oanda

(--pairs defaults to NAS100_USD,SPX500_USD for orb.) See
docs/theory/orb-paper-bot.md.

Gold session breakout paper bot (for the prop-account copy alerts): hourly
XAU_USD candles, the frozen setting from gold_session_lab.py (an hourly close
outside the Asian range in the London morning, stop 1.5 x hourly ATR, 3R
target, 100-hour EMA filter, flat by 16:00 New York, no entries on the 10:00
and 14:00 New York candles). Its own database (forex_gold.db) and its own
OANDA practice sub-account (OANDA_GOLD_ACCOUNT_ID in .env):

    python run_forex_bot.py --strategy gold --broker oanda

No proven edge (see reports/gold_session.html and docs/theory/gold-paper-bot.md).

IBS mean reversion paper bot on the Nasdaq 100 and S&P 500 CFDs (the anomaly
lab's best result, 21 Dec 2026): at 15:55 New York, buy if the index sits in
the bottom 10% of today's cash-session range and above its 200-day average;
sell at 15:55 on the first day it closes in the top 30%, or after 3 nights.
It reuses the stopped EUR/USD hybrid bot's OANDA practice account
(OANDA_ACCOUNT_ID) but keeps its own database (forex_ibs.db):

    python run_forex_bot.py --strategy ibs --broker oanda

See docs/theory/ibs-paper-bot.md.

State is kept per mode so results never mix: forex_state.db (OANDA practice),
forex_live.db (OANDA live), forex_paper.db (paper on live OANDA prices) and
forex_synthetic.db (synthetic replays); donchian uses forex_donchian*.db
instead, and orb forex_orb*.db. --db overrides it. Alerts go to the webhook URL in the
environment variable named by --webhook-env (default QL_WEBHOOK_URL).

Telegram trade alerts (to copy trades by hand): put TELEGRAM_BOT_TOKEN and
TELEGRAM_CHAT_ID in .env (setup: docs/theory/telegram-alerts.md), check them
with --telegram-test, and every bot then sends new trades, fills, stop moves
and closes to that chat. --no-telegram turns it off for one run.

Prop-account copy lines (lot size for e.g. a $2,500 Alpha Direct account,
news-window and Friday warnings, daily/per-asset room): set PROP_BALANCE
and the other PROP_* settings in .env (see .env.example and
docs/theory/prop-account-alerts.md). Fix the tally with prop_ledger.py.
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
from quant_lab.forex.strategies.gold_session import GoldSessionBreakout  # noqa: E402
from quant_lab.forex.strategies.ibs import IBSMeanReversion  # noqa: E402
from quant_lab.forex.strategies.orb import OpeningRangeBreakout  # noqa: E402

# Where each mode keeps its state, and the tag written on its orders and trades.
MODES = {  # (broker, data, live) -> (database, source)
    ("oanda", "oanda", False): ("forex_state.db", "oanda-practice"),
    ("oanda", "oanda", True): ("forex_live.db", "oanda-live"),
    ("paper", "oanda", False): ("forex_paper.db", "paper-oanda-prices"),
    ("paper", "synthetic", False): ("forex_synthetic.db", "paper-synthetic"),
}

STRATEGIES = {"hybrid": ForexHybrid, "breakout": LondonNYBreakout, "pullback": MTFTrendPullback,
              "asian": AsianRangeReversion, "donchian": DonchianTrend, "orb": OpeningRangeBreakout,
              "gold": GoldSessionBreakout, "ibs": IBSMeanReversion}
# Settings per strategy when the bot runs it. Donchian: the setting walk-forward
# picked last in macro_lab.py (55-bar 4H breakout, 3 ATR stop). ORB: the
# setting walk-forward picked last in orb_lab.py ("or15 breakout range rr2"),
# frozen on 4 Dec 2026 for the paper forward test. Don't re-tune it while the
# test runs, or the forward test stops being out of sample.
ORB_FROZEN = {"or_minutes": 15, "mode": "breakout", "stop": "range", "rr": 2.0}
# Gold: the setting walk-forward picked last in gold_session_lab.py, frozen on
# 6 Dec 2026 for the paper forward test. Same rule: don't re-tune it mid-test.
GOLD_FROZEN = {"window": "london", "atr_stop": 1.5, "rr": 3.0, "ema": 100}
# IBS: the setting walk-forward picked last in anomaly_lab.py family 2b
# ("ibs < 0.1, max 3d, above 200d MA", decided at 15:55), frozen 21 Dec 2026.
IBS_FROZEN = {"entry": 0.1, "exit": 0.7, "max_days": 3, "ma": 200}
# IBS makes one decision a day (the bar closing 15:55 New York). The default
# 2-second stale-price breaker blocks ~3% of bars on the PC, which would skip
# that day's trade; a quote up to 30 s old is fine for a once-a-day market order.
IBS_STALE_FEED_SECONDS = 30.0


def risk_limits(strategy: str):
    """Breaker limits for a bot: the defaults, except IBS's looser stale-price check."""
    from quant_lab.forex.config.risk import ForexRiskLimits
    if strategy == "ibs":
        return ForexRiskLimits(stale_feed_seconds=IBS_STALE_FEED_SECONDS)
    return ForexRiskLimits()
BOT_PARAMS = {"donchian": {"entry_channel": 55, "atr_stop": 3.0, "signal_minutes": 240},
              "orb": ORB_FROZEN, "gold": GOLD_FROZEN, "ibs": IBS_FROZEN}
# Per-strategy defaults: (granularity, warm-up bars, macro filters, account id env var).
# ORB warm-up: 5000 five-minute candles (OANDA's maximum per request) is about
# 17 trading days, enough for the 14-session ATR behind the minimum stop.
DEFAULTS = {"donchian": ("H4", 600, "carry,dxy,cot,events", "OANDA_DONCHIAN_ACCOUNT_ID"),
            "orb": ("M5", 5000, "none", "OANDA_ORB_ACCOUNT_ID"),
            "gold": ("H1", 500, "none", "OANDA_GOLD_ACCOUNT_ID"),
            "ibs": ("M5", 5000, "none", "OANDA_ACCOUNT_ID")}   # the stopped hybrid bot's account
FALLBACK = ("M15", 500, "none", "OANDA_ACCOUNT_ID")
DEFAULT_PAIRS = {"orb": "NAS100_USD,SPX500_USD", "gold": "XAU_USD", "ibs": "NAS100_USD,SPX500_USD"}
# ORB's session times are New York's (09:30-16:00), so only US index CFDs fit.
# US30 is allowed but failed the backtest; the forward test is Nasdaq + S&P.
ORB_INSTRUMENTS = ("NAS100_USD", "SPX500_USD", "US30_USD")
GOLD_INSTRUMENTS = ("XAU_USD",)   # the setting was picked on gold only
OWN_DB = ("donchian", "orb", "gold", "ibs")   # strategies with their own state files


def default_db(strategy: str, mode_db: str) -> str:
    """Donchian, ORB and gold keep their own files next to the hybrid bot's:
    forex_donchian.db (practice), forex_donchian_paper.db, ..._live.db, ..._synthetic.db,
    and the same for forex_orb*.db and forex_gold*.db."""
    if strategy not in OWN_DB:
        return mode_db
    if mode_db == "forex_state.db":
        return f"forex_{strategy}.db"
    return mode_db.replace("forex_", f"forex_{strategy}_", 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default=None,
                    help="default EUR_USD (NAS100_USD,SPX500_USD for orb, XAU_USD for gold)")
    ap.add_argument("--strategy", default="hybrid", choices=sorted(STRATEGIES))
    ap.add_argument("--broker", default="paper", choices=["paper", "oanda"])
    ap.add_argument("--data", default=None, choices=["synthetic", "oanda"],
                    help="paper only: 'synthetic' (default) or 'oanda' (live candles). "
                         "--broker oanda always uses live OANDA candles.")
    ap.add_argument("--live", action="store_true", help="OANDA live server (real money)")
    ap.add_argument("--granularity", default=None, help="default M15 (H4 for donchian, M5 for orb, H1 for gold)")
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
    a.pairs = a.pairs or DEFAULT_PAIRS.get(a.strategy, "EUR_USD")
    if a.telegram_test:
        return telegram_test()
    if a.strategy == "orb":
        bad = [s for s in a.pairs.upper().split(",") if s.strip() and s.strip() not in ORB_INSTRUMENTS]
        if bad:
            print(f"orb trades the New York cash session, so only {', '.join(ORB_INSTRUMENTS)}; "
                  f"not {', '.join(bad)}.", file=sys.stderr)
            return 2
        if a.granularity != "M5":
            print("orb was tested on 5-minute candles; use --granularity M5.", file=sys.stderr)
            return 2
    if a.strategy == "ibs":
        bad = [s for s in a.pairs.upper().split(",") if s.strip() and s.strip() not in ORB_INSTRUMENTS]
        if bad or a.granularity != "M5":
            print(f"ibs trades the New York cash session on 5-minute candles: {', '.join(ORB_INSTRUMENTS)} "
                  f"with --granularity M5.", file=sys.stderr)
            return 2
    if a.strategy == "gold":
        bad = [s for s in a.pairs.upper().split(",") if s.strip() and s.strip() not in GOLD_INSTRUMENTS]
        if bad:
            print(f"gold was tested on XAU_USD only; not {', '.join(bad)}.", file=sys.stderr)
            return 2
        if a.granularity != "H1":
            print("gold was tested on hourly candles; use --granularity H1.", file=sys.stderr)
            return 2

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
        if hasattr(strat, "seed_daily") and client is not None:
            seed_daily(strat, client, sym)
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
                                      limits=risk_limits(a.strategy),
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
    if notifier is not None and notifier.prop is not None:
        notifier.prop.start(notifier.send)
    if notifier is not None:
        notifier.send(f"Bot started: {a.strategy} {a.granularity} on {', '.join(b.cfg.symbol for b, _ in runs)} "
                      f"({source}). Trade alerts follow."
                      + (f" Sized for {notifier.prop.rules.name} ${notifier.prop.rules.balance:,.0f}. "
                         f"This bot has no proven edge." if notifier.prop is not None else ""))
    try:
        run_together(runs)
    finally:
        if notifier is not None:
            if notifier.prop is not None:
                notifier.prop.stop()
            notifier.send(f"Bot stopped: {a.strategy} {a.granularity}. Open trades keep their stops.")
            notifier.close(timeout=10)
    for bot, _ in runs:
        t = bot.store.trades()
        print(f"{bot.cfg.symbol}: {len(t)} trades, net P&L {sum(x['net_pnl'] for x in t):,.2f}, "
              f"state {bot.fsm.state.value}", file=sys.stderr)
    print(f"database {a.db}", file=sys.stderr)
    return 0


def seed_daily(strat, client, sym: str, count: int = 300) -> None:
    """Past daily candles (OANDA's default 17:00 New York alignment) for
    strategies that need a long daily history (IBS's 200-day average)."""
    from zoneinfo import ZoneInfo
    from quant_lab.forex.data.oanda import candles_from_oanda
    try:
        data = client.request("GET", f"/v3/instruments/{sym}/candles",
                              params={"price": "M", "granularity": "D", "count": count})
        df = candles_from_oanda(data)
    except Exception as e:  # a missing seed only delays the first trade
        print(f"{sym}: no daily history ({e}); the 200-day average fills in from live sessions", file=sys.stderr)
        return
    ny = ZoneInfo("America/New_York")
    rows = [((ts - pd.Timedelta(seconds=1)).tz_convert(ny).date(), r["high"], r["low"], r["close"])
            for ts, r in df.iterrows()]
    strat.seed_daily(rows)
    print(f"{sym}: seeded {len(rows)} daily closes", file=sys.stderr)


def _macro_block(store, notifier, details) -> None:
    store.log_event("macro_block", "info", **details)
    if notifier is not None:
        notifier.notify(store.bot, "macro_block", "info", details)


def _telegram(a):
    """A TelegramNotifier from .env, or None (with a hint if half set up)."""
    from quant_lab.core.live.telegram import TelegramNotifier
    label = f"{a.strategy} {a.granularity}"
    try:
        from quant_lab.core.live.prop import PropDesk
        prop = PropDesk.from_env(os.environ, source=label, root=Path(__file__).resolve().parent,
                                 macro_dir=Path(a.macro_dir))
    except ValueError as e:
        print(f"Prop-account lines off: {e}", file=sys.stderr)
        prop = None
    n = TelegramNotifier.from_env(label=label, prop=prop)
    if n is None and (os.environ.get("TELEGRAM_BOT_TOKEN") or os.environ.get("TELEGRAM_CHAT_ID")):
        print("Telegram alerts off: set both TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in .env.", file=sys.stderr)
    elif n is not None:
        print("Telegram alerts on" + (" (blocked signals too)" if n.send_blocked else "")
              + (f", sized for {prop.rules.name} ${prop.rules.balance:,.0f}" if prop else ""), file=sys.stderr)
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
