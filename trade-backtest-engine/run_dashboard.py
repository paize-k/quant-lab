#!/usr/bin/env python
"""Open the bot dashboard in your browser.

    pip install -e ".[dashboard]"      # first time only (installs Streamlit)
    python run_dashboard.py

It serves http://localhost:8501 on this computer only. Close it with Ctrl+C
in this terminal; bots you started from it keep running until you stop them
(reopen the dashboard to see and stop them again).

Options: --port 8502 to use another port, --no-browser to not open a tab.

Phone view (read-only, password, reached through Tailscale):

    python run_dashboard.py --phone

serves a second, read-only copy on http://localhost:8502: no Control tab, no
clean-up or repair buttons. It needs QL_DASHBOARD_PASSWORD (10+ characters)
in .env and still listens on this computer only; `tailscale serve --bg 8502`
then makes it reachable from your phone, and nowhere else. Full steps:
docs/theory/phone-dashboard.md.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from quant_lab.core.env import load_env  # noqa: E402
from quant_lab.dashboard.auth import weak_reason  # noqa: E402


def build_command(port: int, no_browser: bool, phone: bool) -> list:
    cmd = [sys.executable, "-m", "streamlit", "run", str(HERE / "src" / "quant_lab" / "dashboard" / "app.py"),
           # Always loopback only. Remote access goes through `tailscale serve`, which
           # forwards to this address; nothing on the network can reach the port directly.
           "--server.address", "127.0.0.1", "--server.port", str(port),
           "--browser.gatherUsageStats", "false", "--client.toolbarMode", "minimal",
           "--server.headless", str(no_browser or phone).lower()]
    if phone:
        cmd += ["--server.runOnSave", "false", "--server.fileWatcherType", "none"]
    return cmd


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=None, help="default 8501, or 8502 with --phone")
    ap.add_argument("--no-browser", action="store_true")
    ap.add_argument("--phone", action="store_true",
                    help="read-only copy with a password, for viewing on your phone via Tailscale")
    a = ap.parse_args(argv)
    port = a.port or (8502 if a.phone else 8501)
    try:
        import streamlit  # noqa: F401
    except ImportError:
        print('Streamlit is not installed. Run:  pip install -e ".[dashboard]"', file=sys.stderr)
        return 1
    if a.phone:
        load_env()      # for QL_DASHBOARD_PASSWORD / QL_MEMECOIN_DB; the bots read .env themselves
    env = {**os.environ, "QL_DASHBOARD_DIR": str(HERE),
           "PYTHONPATH": os.pathsep.join(filter(None, [str(HERE / "src"), os.environ.get("PYTHONPATH")]))}
    if a.phone:
        why = weak_reason(os.environ.get("QL_DASHBOARD_PASSWORD"))
        if why:
            print(f"Not starting the phone view: {why}.\n"
                  "Add a line like  QL_DASHBOARD_PASSWORD=pick-a-long-passphrase  to .env "
                  "(see .env.example), then run this again.", file=sys.stderr)
            return 2
        env["QL_DASHBOARD_READONLY"] = "1"
        print(f"Phone view (read-only) on http://127.0.0.1:{port}\n"
              f"To reach it from your phone, once:  tailscale serve --bg {port}\n"
              "then open https://<this-pc-name>.<your-tailnet>.ts.net on the phone "
              "(tailscale serve status shows the address).")
    else:               # the PC copy: full control, no password (it is not reachable from outside)
        env.pop("QL_DASHBOARD_READONLY", None)
        env.pop("QL_DASHBOARD_PASSWORD", None)
    try:
        return subprocess.call(build_command(port, a.no_browser, a.phone), cwd=HERE, env=env)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
