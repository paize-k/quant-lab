"""Run a bot script so that the dashboard can stop it the way Ctrl+C does,
and restart it if it crashes.

Usage (the dashboard does this for you)::

    python launch.py run_forex_bot.py --pairs EUR_USD --broker oanda
    python launch.py --no-restart run_forex_bot.py ...     # crash = stay down

Why a wrapper: on Windows a program cannot press Ctrl+C in another
program's window. What it *can* send is Ctrl+Break to a process group, which
Python reports as ``SIGBREAK``. This wrapper turns ``SIGBREAK`` into the same
``KeyboardInterrupt`` that Ctrl+C raises, then runs the bot script unchanged.
The bot's own Ctrl+C handling then stops it cleanly: state written, broker
disconnected, open positions left protected by their server-side stops.
On macOS/Linux the dashboard sends ``SIGINT``, which already is Ctrl+C.

Supervisor: if the script dies with an unexpected exception (say the network
was down while it was starting up), the traceback is printed and the script
is started again after 15 s, then 30 s, 60 s... up to 10 minutes between
tries. The bot's own crash recovery (``LiveBot.start`` -> ``reconcile``)
then re-syncs with the broker. It is *not* restarted when:

* it was stopped (Ctrl+C / the dashboard's Stop button);
* it exited on purpose (``SystemExit``, e.g. a bad option or a clean finish);
* the broker refused the credentials (``BrokerAuthError``): a wrong token
  does not fix itself, so the run stays down and the error stays visible;
* it crashed ``MAX_RESTARTS`` times in a row without a healthy hour between.

Only the standard library is imported here, so the bot starts exactly as it
would from the terminal.
"""

from __future__ import annotations

import json
import runpy
import signal
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, List, Optional

FIRST_DELAY = 15.0          # seconds before the first restart
MAX_DELAY = 600.0           # never wait longer than this between restarts
HEALTHY_AFTER = 3600.0      # a run this long resets the back-off
MAX_RESTARTS = 10           # consecutive quick crashes before giving up
NO_RESTART = ("BrokerAuthError",)


def _say(event: str, **info) -> None:
    print(json.dumps({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "level": "WARNING", "event": event, **info}), file=sys.stderr, flush=True)


def _is_fatal(e: BaseException) -> bool:
    return any(c.__name__ in NO_RESTART for c in type(e).__mro__)


def supervise(run: Callable[[], None], restart: bool = True, sleep: Callable[[float], None] = time.sleep,
              clock: Callable[[], float] = time.monotonic) -> int:
    """Call ``run`` until it returns, is stopped, or keeps crashing. Returns the exit code."""
    crashes, delay = 0, FIRST_DELAY
    while True:
        started = clock()
        try:
            run()
            return 0
        except KeyboardInterrupt:
            print('{"event": "stopped_from_dashboard"}', file=sys.stderr, flush=True)
            return 130
        except SystemExit as e:
            code = e.code
            return code if isinstance(code, int) else (0 if code is None else 1)
        except Exception as e:  # noqa: BLE001 - print it, then decide whether to restart
            traceback.print_exc()
            if not restart or _is_fatal(e):
                _say("bot_crashed", error=repr(e), restart=False,
                     reason="restart disabled" if not restart else "credentials refused: fix .env, then Start")
                return 1
            if clock() - started >= HEALTHY_AFTER:
                crashes, delay = 0, FIRST_DELAY
            crashes += 1
            if crashes > MAX_RESTARTS:
                _say("bot_crashed", error=repr(e), restart=False,
                     reason=f"crashed {MAX_RESTARTS} times in a row; giving up")
                return 1
            _say("bot_restarting", error=repr(e), attempt=crashes, of=MAX_RESTARTS, wait_s=delay)
            try:
                sleep(delay)
            except KeyboardInterrupt:
                print('{"event": "stopped_from_dashboard"}', file=sys.stderr, flush=True)
                return 130
            delay = min(delay * 2, MAX_DELAY)


def main(argv: Optional[List[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    restart = True
    if args and args[0] == "--no-restart":
        restart, args = False, args[1:]
    if not args:
        print("usage: launch.py [--no-restart] SCRIPT [ARGS...]", file=sys.stderr)
        return 2
    script = Path(args[0]).resolve()
    script_argv = [str(script), *args[1:]]
    if hasattr(signal, "SIGBREAK"):                         # Windows only
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
    sys.path.insert(0, str(script.parent))

    def run() -> None:
        sys.argv = list(script_argv)                        # fresh for every (re)start
        runpy.run_path(str(script), run_name="__main__")

    return supervise(run, restart=restart)


if __name__ == "__main__":
    raise SystemExit(main())
