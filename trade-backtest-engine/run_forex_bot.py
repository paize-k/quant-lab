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

State is kept per mode so results never mix: forex_state.db (OANDA practice),
forex_live.db (OANDA live), forex_paper.db (paper on live OANDA prices) and
forex_synthetic.db (synthetic replays). --db overrides it. Alerts go to the webhook URL in the
environment variable named by --webhook-env (default QL_WEBHOOK_URL).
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
    AsianRangeReversion, ForexHybrid, LondonNYBreakout, MTFTrendPullback,
)

# Where each mode keeps its state, and the tag written on its orders and trades.
MODES = {  # (broker, data, live) -> (database, source)
    ("oanda", "oanda", False): ("forex_state.db", "oanda-practice"),
    ("oanda", "oanda", True): ("forex_live.db", "oanda-live"),
    ("paper", "oanda", False): ("forex_paper.db", "paper-oanda-prices"),
    ("paper", "synthetic", False): ("forex_synthetic.db", "paper-synthetic"),
}

STRATEGIES = {"hybrid": ForexHybrid, "breakout": LondonNYBreakout, "pullback": MTFTrendPullback,
              "asian": AsianRangeReversion}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", default="EUR_USD")
    ap.add_argument("--strategy", default="hybrid", choices=sorted(STRATEGIES))
    ap.add_argument("--broker", default="paper", choices=["paper", "oanda"])
    ap.add_argument("--data", default=None, choices=["synthetic", "oanda"],
                    help="paper only: 'synthetic' (default) or 'oanda' (live candles). "
                         "--broker oanda always uses live OANDA candles.")
    ap.add_argument("--live", action="store_true", help="OANDA live server (real money)")
    ap.add_argument("--granularity", default="M15")
    ap.add_argument("--days", type=int, default=30, help="synthetic days to replay")
    ap.add_argument("--warmup-bars", type=int, default=500)
    ap.add_argument("--balance", type=float, default=100_000.0, help="paper starting balance")
    ap.add_argument("--db", default=None, help="state file (default depends on the mode, see above)")
    ap.add_argument("--webhook-env", default="QL_WEBHOOK_URL")
    ap.add_argument("--kill", action="store_true", help="flatten, cancel and halt every pair, then exit")
    a = ap.parse_args(argv)
    load_env()  # secrets from .env (see .env.example); terminal values win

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
    default_db, source = MODES[(a.broker, a.data, a.live)]
    a.db = a.db or default_db
    client = None
    if a.broker == "oanda" or a.data == "oanda":
        from quant_lab.forex.execution.oanda import OandaClient
        client = OandaClient(live=a.live)

    store = StateStore(a.db, "forex", source)
    webhook = os.environ.get(a.webhook_env)
    runs = []
    for sym in [s.strip().upper() for s in a.pairs.split(",") if s.strip()]:
        pair = get_pair(sym)
        strat_cls = STRATEGIES[a.strategy]
        strat = strat_cls(pair=sym) if "pair" in strat_cls.default_params else strat_cls()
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
                                      initial_balance=a.balance, webhook_url=webhook,
                                      max_bar_age=2 * bar_len if a.data == "oanda" else None,
                                      log_bars=a.data == "oanda", source=source)
        if a.kill:
            bot.start()
            bot.kill_switch("manual kill switch")
            continue
        bot.report("run_config", source=source, broker=a.broker, data=a.data, strategy=a.strategy,
                   granularity=a.granularity, db=a.db)
        hooks = [broker.on_bar] if hasattr(broker, "on_bar") else []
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
    run_together(runs)
    for bot, _ in runs:
        t = bot.store.trades()
        print(f"{bot.cfg.symbol}: {len(t)} trades, net P&L {sum(x['net_pnl'] for x in t):,.2f}, "
              f"state {bot.fsm.state.value}", file=sys.stderr)
    print(f"database {a.db}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
