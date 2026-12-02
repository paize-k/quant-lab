"""Load secrets from a local ``.env`` file (stdlib only).

Broker credentials such as ``OANDA_API_TOKEN`` are read from environment
variables. Typing ``set ...`` in every new terminal is tedious, so this
module reads ``KEY=value`` lines from a ``.env`` file instead. The file is
git-ignored; ``.env.example`` (committed) lists the keys with no values.

Search order: the current directory and each parent, then this package's
project folder (``trade-backtest-engine/``) and its parent. The first
``.env`` found wins. Variables already set in the environment are never
overwritten, so a value set in the terminal still takes priority.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

_PROJECT_DIR = Path(__file__).resolve().parents[3]  # .../trade-backtest-engine


def find_env_file(start: Optional[Path] = None) -> Optional[Path]:
    start = Path(start or Path.cwd()).resolve()
    candidates = [start, *start.parents, _PROJECT_DIR, _PROJECT_DIR.parent]
    for folder in candidates:
        path = folder / ".env"
        if path.is_file():
            return path
    return None


def parse_env(text: str) -> Dict[str, str]:
    """``KEY=value`` per line; ``#`` comments, blank lines, ``export`` and quotes allowed."""
    values: Dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if key:
            values[key] = value
    return values


def load_env(path: Optional[Path] = None) -> Optional[Path]:
    """Copy keys from ``.env`` into ``os.environ`` (empty values are skipped).

    Returns the file that was read, or ``None`` if there is none.
    """
    path = Path(path) if path else find_env_file()
    if path is None or not path.is_file():
        return None
    for key, value in parse_env(path.read_text(encoding="utf-8-sig")).items():
        if value and not os.environ.get(key):
            os.environ[key] = value
    return path
