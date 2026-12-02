#!/usr/bin/env python
"""Open the bot dashboard in your browser.

    pip install -e ".[dashboard]"      # first time only (installs Streamlit)
    python run_dashboard.py

It serves http://localhost:8501 on this computer only. Close it with Ctrl+C
in this terminal; bots you started from it keep running until you stop them
(reopen the dashboard to see and stop them again).

Options: --port 8502 to use another port, --no-browser to not open a tab.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8501)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    try:
        import streamlit  # noqa: F401
    except ImportError:
        print('Streamlit is not installed. Run:  pip install -e ".[dashboard]"', file=sys.stderr)
        return 1
    env = {**os.environ, "QL_DASHBOARD_DIR": str(HERE),
           "PYTHONPATH": os.pathsep.join(filter(None, [str(HERE / "src"), os.environ.get("PYTHONPATH")]))}
    cmd = [sys.executable, "-m", "streamlit", "run", str(HERE / "src" / "quant_lab" / "dashboard" / "app.py"),
           "--server.address", "127.0.0.1", "--server.port", str(a.port),
           "--browser.gatherUsageStats", "false", "--client.toolbarMode", "minimal", "--server.headless", str(a.no_browser).lower()]
    try:
        return subprocess.call(cmd, cwd=HERE, env=env)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
