"""Run a bot script so that the dashboard can stop it the way Ctrl+C does.

Usage (the dashboard does this for you)::

    python launch.py run_forex_bot.py --pairs EUR_USD --broker oanda

Why a wrapper: on Windows a program cannot press Ctrl+C in another
program's window. What it *can* send is Ctrl+Break to a process group, which
Python reports as ``SIGBREAK``. This wrapper turns ``SIGBREAK`` into the same
``KeyboardInterrupt`` that Ctrl+C raises, then runs the bot script unchanged.
The bot's own Ctrl+C handling then stops it cleanly: state written, broker
disconnected, open positions left protected by their server-side stops.
On macOS/Linux the dashboard sends ``SIGINT``, which already is Ctrl+C.

Only the standard library is imported here, so the bot starts exactly as it
would from the terminal.
"""

from __future__ import annotations

import runpy
import signal
import sys
from pathlib import Path


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: launch.py SCRIPT [ARGS...]", file=sys.stderr)
        return 2
    script = Path(sys.argv[1]).resolve()
    sys.argv = [str(script), *sys.argv[2:]]
    if hasattr(signal, "SIGBREAK"):                         # Windows only
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
    sys.path.insert(0, str(script.parent))
    try:
        runpy.run_path(str(script), run_name="__main__")
    except KeyboardInterrupt:
        print('{"event": "stopped_from_dashboard"}', file=sys.stderr)
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
