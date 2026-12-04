#!/usr/bin/env python
"""Record the strategy search in docs/strategy_search.json (the dashboard's
Strategy search tab draws this file).

    python log_strategy.py list
    python log_strategy.py queue orb-5m "5-min opening range breakout" --source "Zarattini & Aziz" \\
        --data "OANDA 5-min index CFDs" --why "published evidence, low costs" --rank 1
    python log_strategy.py start orb-5m --note "downloading data"
    python log_strategy.py block hvn-absorption --note "needs paid Databento data"
    python log_strategy.py result orb-5m --wf-sharpe 0.21 --dsr 0.12 --pbo 0.55 \\
        --trades-week 4.5 --net-return 1.8 --pr 27 --report reports/orb.html --note "..."
    python log_strategy.py paper orb-5m --setting "or15 breakout range rr2" \
        --instruments NAS100_USD,SPX500_USD --bot "run_forex_bot.py --strategy orb" --pr 29
    python log_strategy.py paper-stop orb-5m --note "3 months done, see report"
    python log_strategy.py check

`result` grades automatically with the strategy_lab thresholds unless you
pass --grade. Every change adds a line to the activity feed. Commit the
file with the PR that holds the test, so the dashboard updates on git pull.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from quant_lab.research import search_log as S  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", type=Path, default=None, help=f"default: {S.DEFAULT_PATH}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="print the pipeline and the results")
    sub.add_parser("check", help="validate the file")
    q = sub.add_parser("queue", help="add a new idea")
    q.add_argument("id")
    q.add_argument("name")
    q.add_argument("--source", default="")
    q.add_argument("--data", default="")
    q.add_argument("--why", default="")
    q.add_argument("--rank", type=int)
    q.add_argument("--status", choices=S.PIPELINE, default=S.QUEUED)
    for name, status in (("start", S.TESTING), ("block", S.BLOCKED), ("requeue", S.QUEUED)):
        p = sub.add_parser(name, help=f"mark an idea {S.LABELS[status].lower()}")
        p.add_argument("id")
        p.add_argument("--note", default="")
        p.set_defaults(status=status)
    r = sub.add_parser("result", help="record a test's result and verdict")
    r.add_argument("id")
    r.add_argument("--wf-sharpe", type=float)
    r.add_argument("--dsr", type=float, help="deflated Sharpe, 0..1")
    r.add_argument("--pbo", type=float, help="probability of backtest overfitting, 0..1")
    r.add_argument("--trades-week", type=float)
    r.add_argument("--net-return", type=float, help="walk-forward net return per year, %%")
    r.add_argument("--grade", choices=("auto",) + S.VERDICTS, default="auto")
    r.add_argument("--note", default="")
    r.add_argument("--pr", type=int)
    r.add_argument("--report")
    r.add_argument("--data")
    pp = sub.add_parser("paper", help="start a paper forward test of a tested idea")
    pp.add_argument("id")
    pp.add_argument("--setting", required=True, help="the frozen setting the bot trades")
    pp.add_argument("--instruments", required=True)
    pp.add_argument("--bot", default="", help="how the bot is started")
    pp.add_argument("--pr", type=int)
    pp.add_argument("--note", default="")
    ps = sub.add_parser("paper-stop", help="end a paper forward test")
    ps.add_argument("id")
    ps.add_argument("--note", default="")
    a = ap.parse_args(argv)

    path = a.file or HERE / S.DEFAULT_PATH
    try:
        log = S.load(path)
        if a.cmd == "check":
            print(f"OK: {len(log.strategies)} ideas, {len(log.activity)} activity lines")
            return 0
        if a.cmd == "list":
            for s in log.queue():
                print(f"  {S.LABELS[s['status']]:<9} #{s.get('rank') or '-':<3} {s['id']:<24} {s['name']}")
            for s in log.tested():
                m = s.get("metrics") or {}
                wf = "" if m.get("wf_sharpe") is None else f"WF {m['wf_sharpe']:+.2f}"
                paper = s.get("paper") or {}
                on = f"  paper since {paper['since']}" if paper and not paper.get("until") else ""
                print(f"  {S.LABELS[s['status']]:<9} {s['tested']} {s['id']:<24} {wf}{on}")
            return 0
        if a.cmd == "queue":
            log.queue_idea(a.id, a.name, source=a.source, data=a.data, why=a.why, rank=a.rank, status=a.status)
        elif a.cmd in ("start", "block", "requeue"):
            log.set_status(a.id, a.status, a.note)
        elif a.cmd == "paper":
            log.start_paper(a.id, setting=a.setting, instruments=a.instruments, bot=a.bot, pr=a.pr, note=a.note)
        elif a.cmd == "paper-stop":
            log.stop_paper(a.id, a.note)
        elif a.cmd == "result":
            metrics = {"wf_sharpe": a.wf_sharpe, "deflated_sharpe": a.dsr, "pbo": a.pbo,
                       "trades_per_week": a.trades_week, "net_return_pct_yr": a.net_return}
            s = log.record_result(a.id, metrics, status=a.grade, note=a.note, pr=a.pr, report=a.report, data=a.data)
            print(f"{a.id}: {S.LABELS[s['status']]}")
        S.save(log, path)
    except S.SearchLogError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(log.activity[-1]["text"] if a.cmd not in ("list", "check") else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
