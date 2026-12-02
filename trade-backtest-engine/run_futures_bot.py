#!/usr/bin/env python
"""Run the CME futures bot.

Paper trading on synthetic data (no account needed, the default):

    python run_futures_bot.py --symbol MES --strategy hybrid

Paper on recorded bars (CSV indexed by bar close time, Chicago, with open/high/low/close/volume):

    python run_futures_bot.py --symbol MES --data bars.csv

IB Gateway paper account (start Gateway first, API port 4002):

    pip install ib_async
    python run_futures_bot.py --symbol MES --broker ib --ib-port 4002

Emergency stop (flatten this bot's positions, cancel orders, halt):

    python run_futures_bot.py --symbol MES --broker ib --kill

State is kept in futures_state.db (IB/Rithmic) or futures_paper.db (paper),
so paper results never mix with a broker's. Alerts go to the webhook URL in the
environment variable named by --webhook-env (default QL_WEBHOOK_URL).
"""

from __future__ import annotations

import argparse
from datetime import timedelta
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from quant_lab.core.env import load_env  # noqa: E402
from quant_lab.core.live import ReplayFeed  # noqa: E402
from quant_lab.futures.config import get_contract  # noqa: E402
from quant_lab.futures.execution import DEFAULT_DB, build_futures_bot  # noqa: E402

PAPER_DB = "futures_paper.db"   # paper runs never share a file with a real broker
from quant_lab.futures.strategies import (  # noqa: E402
    FuturesHybrid, OpeningRangeBreakout, TrendMomentum, VWAPReversion,
)

STRATEGIES = {"hybrid": FuturesHybrid, "trend": TrendMomentum, "vwap": VWAPReversion,
              "orb": OpeningRangeBreakout}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--symbol", default="MES", choices=["MES", "MNQ", "MGC", "6E"])
    ap.add_argument("--strategy", default="hybrid", choices=sorted(STRATEGIES))
    ap.add_argument("--broker", default="paper", choices=["paper", "ib", "rithmic"])
    ap.add_argument("--data", default="synthetic",
                    help="paper only: 'synthetic' or a CSV path (real brokers use their live bars)")
    ap.add_argument("--days", type=int, default=20, help="synthetic days to replay")
    ap.add_argument("--bar-minutes", type=int, default=5)
    ap.add_argument("--warmup-bars", type=int, default=300)
    ap.add_argument("--balance", type=float, default=100_000.0, help="paper starting balance")
    ap.add_argument("--db", default=None,
                    help=f"state file (default {DEFAULT_DB} for ib/rithmic, {PAPER_DB} for paper)")
    ap.add_argument("--ib-host", default="127.0.0.1")
    ap.add_argument("--ib-port", type=int, default=4002)
    ap.add_argument("--ib-client-id", type=int, default=17)
    ap.add_argument("--webhook-env", default="QL_WEBHOOK_URL")
    ap.add_argument("--kill", action="store_true", help="flatten, cancel and halt, then exit")
    a = ap.parse_args(argv)
    load_env()  # secrets from .env (see .env.example); terminal values win

    a.db = a.db or (PAPER_DB if a.broker == "paper" else DEFAULT_DB)
    source = (f"paper-{'synthetic' if a.data == 'synthetic' else 'csv'}" if a.broker == "paper"
              else f"{a.broker}-paper")    # IB/Rithmic paper accounts; no live mode yet
    spec = get_contract(a.symbol)
    broker = None
    if a.broker == "ib":
        from quant_lab.futures.execution.ib_gateway import IBGatewayAdapter
        broker = IBGatewayAdapter(a.ib_host, a.ib_port, a.ib_client_id)
    elif a.broker == "rithmic":
        from quant_lab.futures.execution.rithmic import RithmicAdapter
        broker = RithmicAdapter()
    bot, broker = build_futures_bot(STRATEGIES[a.strategy](), spec, broker=broker, db_path=a.db,
                                    initial_balance=a.balance, webhook_url=os.environ.get(a.webhook_env),
                                    max_bar_age=None if a.broker == "paper" else
                                    timedelta(minutes=2 * a.bar_minutes),
                                    log_bars=a.broker != "paper", source=source)
    if a.kill:
        bot.start()
        bot.kill_switch("manual kill switch")
        return 0
    bot.report("run_config", source=source, broker=a.broker, data=a.data, strategy=a.strategy, db=a.db)

    if a.broker != "paper":
        # A real account always trades on live bars from the same connection.
        from quant_lab.futures.execution.ib_gateway import IBBarFeed
        broker.connect()
        feed = IBBarFeed(broker, a.symbol, a.bar_minutes)
    else:
        from quant_lab.core.data import bars_from_dataframe
        if a.data == "synthetic":
            from quant_lab.futures.data.synthetic import synthetic_intraday
            df = synthetic_intraday(spec, days=a.days, bar_minutes=a.bar_minutes)
        else:
            import pandas as pd
            df = pd.read_csv(a.data, index_col=0, parse_dates=True)
        bars = list(bars_from_dataframe(df, symbol=a.symbol, tz="America/Chicago"))
        feed = ReplayFeed(bars, warmup_bars=min(a.warmup_bars, len(bars) // 4), hooks=[broker.on_bar])
    bot.run(feed)
    trades = bot.store.trades()
    print(f"\n{len(trades)} trades, net P&L {sum(t['net_pnl'] for t in trades):,.2f}; "
          f"final state {bot.fsm.state.value}; database {a.db}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
