"""Start and stop the bot scripts from the dashboard.

Each bot runs as its own child process, exactly the command you would type
in a terminal (``python run_forex_bot.py --pairs EUR_USD --broker oanda``),
wrapped by ``launch.py`` so it can be stopped cleanly. Its output (the JSON
log lines) goes to ``logs/<name>-<time>.log``.

The list of runs is saved to ``dashboard_runs.json`` next to the bots, so
closing and reopening the dashboard does not lose track of bots that are
still running: they keep trading on their own, and the dashboard finds them
again by process id.

Safety rules enforced here, not just in the page:

* commands are built from fixed choices (pairs must look like ``EUR_USD``),
  never from free text pasted into a shell;
* the real-money server (``--live``) cannot be started from the dashboard;
* the same instrument cannot be started twice into the same database.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence

IS_WINDOWS = os.name == "nt"
LAUNCH = Path(__file__).with_name("launch.py")
RUNS_FILE = "dashboard_runs.json"

# Must match STRATEGIES in run_forex_bot.py / run_futures_bot.py (a test checks).
FOREX_STRATEGIES = ("asian", "breakout", "donchian", "gold", "hybrid", "ibs", "orb", "pullback")
FUTURES_STRATEGIES = ("hybrid", "orb", "trend", "vwap")
FOREX_BROKERS = ("paper", "oanda")
FUTURES_BROKERS = ("paper", "ib", "rithmic")
FUTURES_SYMBOLS = ("MES", "MNQ", "MGC", "6E")
GRANULARITIES = ("M1", "M5", "M15", "M30", "H1", "H4", "D")
# Default state file per mode: must match MODES in run_forex_bot.py and the
# defaults in run_futures_bot.py (a test checks). Paper never shares a file
# with a broker, so its results and its bot state can't mix with real ones.
FOREX_DBS = {("oanda", "oanda"): "forex_state.db", ("paper", "oanda"): "forex_paper.db",
             ("paper", "synthetic"): "forex_synthetic.db"}
# The Donchian trend bot's basket (run_forex_bot.py docstring) and bar size,
# the ORB paper bot's two index CFDs and the gold bot. Must match run_forex_bot.py (tested).
DONCHIAN_PAIRS = "EUR_USD,GBP_USD,AUD_USD,USD_JPY,USD_CHF,USD_CAD,EUR_JPY"
ORB_PAIRS = "NAS100_USD,SPX500_USD"
STRATEGY_PAIRS = {"donchian": DONCHIAN_PAIRS, "orb": ORB_PAIRS, "gold": "XAU_USD", "ibs": ORB_PAIRS}
STRATEGY_GRANULARITY = {"donchian": "H4", "orb": "M5", "gold": "H1", "ibs": "M5"}
OWN_DB = ("donchian", "orb", "gold", "ibs")


def forex_default_db(strategy: str, broker: str, data: str) -> str:
    """State file for a forex run; must match default_db() in run_forex_bot.py.
    Donchian, ORB and gold keep their own files (forex_donchian.db, forex_orb.db,
    forex_gold.db on practice) so they never share a database with the hybrid bot."""
    mode_db = FOREX_DBS[("oanda", "oanda") if broker == "oanda" else (broker, data)]
    if strategy not in OWN_DB:
        return mode_db
    if mode_db == "forex_state.db":
        return f"forex_{strategy}.db"
    return mode_db.replace("forex_", f"forex_{strategy}_", 1)
FUTURES_DBS = {"paper": "futures_paper.db", "ib": "futures_state.db", "rithmic": "futures_state.db"}
# EUR_USD, or an index CFD such as NAS100_USD / DE30_EUR
_PAIR = re.compile(r"^(?:[A-Z]{3}|[A-Z]{2,4}[0-9]{2,3})_[A-Z]{3}$")


class CommandError(ValueError):
    pass


# ---------------------------------------------------------------- commands
@dataclass
class BotCommand:
    """What to run: the script, its arguments, and the instruments it trades
    (used to stop two copies of the same bot sharing one database)."""
    kind: str                     # "forex" or "futures"
    script: str
    args: List[str]
    symbols: List[str]
    db: str

    @property
    def label(self) -> str:
        return f"{self.kind} {'+'.join(self.symbols)}"

    def display(self) -> str:
        return " ".join(["python", self.script, *self.args])


def _parse_pairs(pairs: str) -> List[str]:
    out = [p.strip().upper() for p in pairs.replace(" ", ",").split(",") if p.strip()]
    if not out:
        raise CommandError("enter at least one pair, e.g. EUR_USD")
    bad = [p for p in out if not _PAIR.match(p)]
    if bad:
        raise CommandError(f"pairs look like EUR_USD (or NAS100_USD); not valid: {', '.join(bad)}")
    return list(dict.fromkeys(out))


def _check(value: str, allowed: Sequence[str], what: str) -> str:
    if value not in allowed:
        raise CommandError(f"unknown {what} {value!r}; choose one of {', '.join(allowed)}")
    return value


def _db_name(db: str) -> str:
    name = Path(db).name
    if not name.endswith(".db") or name != db:
        raise CommandError("the database must be a plain file name ending in .db, e.g. forex_state.db")
    return name


def forex_command(pairs: str = "EUR_USD", strategy: str = "hybrid", broker: str = "paper",
                  data: str = "synthetic", granularity: str = "M15", days: int = 30,
                  balance: float = 100_000.0, db: Optional[str] = None, kill: bool = False) -> BotCommand:
    syms = _parse_pairs(pairs)
    _check(strategy, FOREX_STRATEGIES, "strategy")
    _check(broker, FOREX_BROKERS, "broker")
    _check(data, ("synthetic", "oanda"), "data source")
    _check(granularity, GRANULARITIES, "granularity")
    if broker == "oanda":
        data = "oanda"                    # a real account always trades live prices
    if strategy in STRATEGY_GRANULARITY:   # its own candles unless chosen otherwise
        granularity = STRATEGY_GRANULARITY[strategy] if granularity == "M15" else granularity
    db = db or forex_default_db(strategy, broker, data)
    args = ["--pairs", ",".join(syms), "--strategy", strategy, "--broker", broker, "--data", data,
            "--granularity", granularity, "--db", _db_name(db)]
    if data == "synthetic":
        args += ["--days", str(int(days))]
    if broker == "paper":
        args += ["--balance", f"{float(balance):g}"]
    if kill:
        args.append("--kill")
    return BotCommand("forex", "run_forex_bot.py", args, syms, _db_name(db))


def futures_command(symbol: str = "MES", strategy: str = "hybrid", broker: str = "paper",
                    days: int = 20, bar_minutes: int = 5, balance: float = 100_000.0,
                    db: Optional[str] = None, ib_port: int = 4002, kill: bool = False) -> BotCommand:
    _check(symbol, FUTURES_SYMBOLS, "symbol")
    _check(strategy, FUTURES_STRATEGIES, "strategy")
    _check(broker, FUTURES_BROKERS, "broker")
    db = db or FUTURES_DBS[broker]
    args = ["--symbol", symbol, "--strategy", strategy, "--broker", broker,
            "--bar-minutes", str(int(bar_minutes)), "--db", _db_name(db)]
    if broker == "paper":
        args += ["--data", "synthetic", "--days", str(int(days)), "--balance", f"{float(balance):g}"]
    if broker == "ib":
        args += ["--ib-port", str(int(ib_port))]
    if kill:
        args.append("--kill")
    return BotCommand("futures", "run_futures_bot.py", args, [symbol], _db_name(db))


# -------------------------------------------------------------- processes
def pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if IS_WINDOWS:
        import ctypes
        k32 = ctypes.windll.kernel32
        h = k32.OpenProcess(0x1000, False, pid)        # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        try:
            code = ctypes.c_ulong()
            k32.GetExitCodeProcess(h, ctypes.byref(code))
            return code.value == 259                    # STILL_ACTIVE
        finally:
            k32.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


@dataclass
class Run:
    id: str
    label: str
    kind: str
    symbols: List[str]
    db: str
    command: str
    pid: int
    started: str
    log: str
    stopped: Optional[str] = None
    exit_code: Optional[int] = None
    running: bool = field(default=False, compare=False)


class BotManager:
    """Owns the bot processes started from the dashboard. ``workdir`` is the
    folder the bots run in (``trade-backtest-engine/``): their databases,
    paper accounts and ``.env`` are found relative to it, as in a terminal."""

    def __init__(self, workdir: Path, python: str = sys.executable) -> None:
        self.workdir = Path(workdir).resolve()
        self.python = python
        self.logs = self.workdir / "logs"
        self.runs_file = self.workdir / RUNS_FILE
        self._procs: Dict[int, subprocess.Popen] = {}

    # ------------------------------------------------------------- state
    def _load(self) -> List[Run]:
        try:
            raw = json.loads(self.runs_file.read_text())
        except (OSError, ValueError):
            return []
        fields = Run.__dataclass_fields__
        return [Run(**{k: v for k, v in r.items() if k in fields}) for r in raw]

    def _save(self, runs: List[Run]) -> None:
        data = [{k: v for k, v in asdict(r).items() if k != "running"} for r in runs]
        tmp = self.runs_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        tmp.replace(self.runs_file)

    def _is_running(self, run: Run) -> bool:
        if run.stopped:
            return False
        proc = self._procs.get(run.pid)
        if proc is not None:                    # our own child: poll() also reaps it
            code = proc.poll()
            if code is not None:
                run.exit_code = code
            return code is None
        return pid_alive(run.pid)

    def runs(self) -> List[Run]:
        """All known runs, newest first, with ``running`` filled in. A run
        whose process has gone is marked stopped and saved that way."""
        runs, changed = self._load(), False
        for r in runs:
            r.running = self._is_running(r)
            if not r.running and not r.stopped:
                r.stopped = _now()
                changed = True
        if changed:
            self._save(runs)
        return sorted(runs, key=lambda r: r.started, reverse=True)

    def running_symbols(self, db: str) -> Dict[str, Run]:
        return {s: r for r in self.runs() if r.running and r.db == db for s in r.symbols}

    # ------------------------------------------------------------- start
    def start(self, cmd: BotCommand) -> Run:
        clash = [s for s in cmd.symbols if s in self.running_symbols(cmd.db)]
        if clash:
            raise CommandError(f"{', '.join(clash)} is already running into {cmd.db}; stop it first")
        script = self.workdir / cmd.script
        if not script.is_file():
            raise CommandError(f"{cmd.script} not found in {self.workdir}")
        self.logs.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        log_path = self.logs / f"{cmd.kind}-{'_'.join(cmd.symbols)}-{stamp}.log"
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        kw: Dict[str, object] = {}
        if IS_WINDOWS:
            kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kw["start_new_session"] = True
        with open(log_path, "ab") as log:
            proc = subprocess.Popen([self.python, str(LAUNCH), str(script), *cmd.args],
                                    cwd=self.workdir, stdout=log, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL, env=env, **kw)
        self._procs[proc.pid] = proc
        run = Run(id=f"{stamp}-{proc.pid}", label=cmd.label, kind=cmd.kind, symbols=cmd.symbols,
                  db=cmd.db, command=cmd.display(), pid=proc.pid, started=_now(),
                  log=str(log_path.relative_to(self.workdir)), running=True)
        self._save([run, *self._load()])
        return run

    def run_once(self, cmd: BotCommand, timeout: float = 120.0) -> subprocess.CompletedProcess:
        """Run a short command to completion (the ``--kill`` switch)."""
        return subprocess.run([self.python, str(self.workdir / cmd.script), *cmd.args],
                              cwd=self.workdir, capture_output=True, text=True, timeout=timeout,
                              env={**os.environ, "PYTHONIOENCODING": "utf-8"})

    # -------------------------------------------------------------- stop
    def stop(self, run_id: str, timeout: float = 20.0) -> Run:
        """Ask the bot to stop as if Ctrl+C was pressed; if it has not exited
        after ``timeout`` seconds, terminate it. Either way open positions
        keep their server-side stop orders at the broker."""
        runs = self._load()
        run = next((r for r in runs if r.id == run_id), None)
        if run is None:
            raise CommandError(f"no run {run_id}")
        if self._is_running(run):
            _interrupt(run.pid)
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline and self._is_running(run):
                time.sleep(0.2)
            if self._is_running(run):
                _terminate(run.pid, self._procs.get(run.pid))
                time.sleep(0.5)
                self._is_running(run)
        run.stopped = run.stopped or _now()
        self._save(runs)
        return run

    def forget_stopped(self) -> int:
        runs = self.runs()
        keep = [r for r in runs if r.running]
        self._save(keep)
        return len(runs) - len(keep)

    def log_tail(self, run: Run, lines: int = 200) -> str:
        return tail(self.workdir / run.log, lines)


def _interrupt(pid: int) -> None:
    try:
        if IS_WINDOWS:
            os.kill(pid, signal.CTRL_BREAK_EVENT)    # caught by launch.py as Ctrl+C
        else:
            os.killpg(pid, signal.SIGINT)
    except (OSError, ProcessLookupError):
        pass


def _terminate(pid: int, proc: Optional[subprocess.Popen]) -> None:
    try:
        if proc is not None:
            proc.terminate()
        elif IS_WINDOWS:
            subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"], capture_output=True)
        else:
            os.killpg(pid, signal.SIGTERM)
    except (OSError, ProcessLookupError):
        pass


def tail(path: Path, lines: int = 200) -> str:
    """Last ``lines`` lines of a text file (reads at most the last 256 KB)."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 256_000))
            data = f.read().decode("utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(data.splitlines()[-lines:])


def pretty_log(text: str) -> str:
    """Turn the bots' JSON log lines into ``time LEVEL event key=value``;
    lines that are not JSON (tracebacks, the final summary) pass through."""
    out = []
    for line in text.splitlines():
        try:
            d = json.loads(line)
        except ValueError:
            out.append(line)
            continue
        if not isinstance(d, dict):
            out.append(line)
            continue
        ts = str(d.pop("ts", ""))[11:19]
        level = str(d.pop("level", "")).ljust(8)
        d.pop("logger", None)
        d.pop("bot", None)
        event = d.pop("event", d.pop("message", ""))
        rest = " ".join(f"{k}={v}" for k, v in d.items())
        out.append(f"{ts} {level} {event} {rest}".rstrip())
    return "\n".join(out)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
