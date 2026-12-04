"""Progress of a running backtest lab, for the dashboard's progress bar.

A lab (``orb_lab.py``, ``hvn_lab.py`` ...) writes one small JSON file while
it runs: which idea it is testing, how many backtest runs are done out of the
total, the current stage, and when it started. The dashboard's Strategy
search tab reads it and draws a progress bar on the idea marked "testing".

The file lives in the user's home folder (``~/.quant_lab/lab_progress.json``)
rather than in the repository, so a lab run from a scratch clone (for example
one in %TEMP%) still shows up on the dashboard running from the main clone.
Writes are atomic (temp file + rename) so the dashboard never reads half a file.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

DEFAULT_PATH = Path.home() / ".quant_lab" / "lab_progress.json"
STALE_SECONDS = 15 * 60     # no update for this long while "running" -> probably stopped


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class LabProgress:
    idea: str                       # id in strategy_search.json, e.g. "orb-ema-filter"
    total: int                      # backtest runs planned
    done: int = 0
    stage: str = ""
    state: str = "running"          # running | done | failed
    started: str = field(default_factory=_now)
    updated: str = field(default_factory=_now)
    path: Optional[Path] = None

    def __post_init__(self) -> None:
        self._t0 = time.time()
        self.write()

    # ----------------------------------------------------------- updates
    def advance(self, n: int = 1, stage: Optional[str] = None) -> None:
        self.done = min(self.total, self.done + n)
        if stage is not None:
            self.stage = stage
        self.write()

    def set_stage(self, stage: str) -> None:
        self.stage = stage
        self.write()

    def finish(self, ok: bool = True) -> None:
        self.state = "done" if ok else "failed"
        if ok:
            self.done = self.total
        self.write()

    # -------------------------------------------------------------- io
    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("path")
        return d

    def write(self) -> None:
        self.updated = _now()
        p = Path(self.path or DEFAULT_PATH)
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.to_dict(), indent=1), encoding="utf-8")
            os.replace(tmp, p)
        except OSError:
            pass                    # progress is a nicety; never break a backtest over it


def read(path: Optional[Path] = None) -> Optional[dict]:
    """The last progress written, plus ``pct``, ``eta_s`` (seconds, or None)
    and ``stale`` (running but silent for STALE_SECONDS). None if no file."""
    p = Path(path or DEFAULT_PATH)
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    total = max(int(d.get("total") or 0), 1)
    done = min(int(d.get("done") or 0), total)
    d["pct"] = done / total
    now = datetime.now(timezone.utc)
    try:
        started = datetime.fromisoformat(d["started"])
        updated = datetime.fromisoformat(d["updated"])
    except (KeyError, ValueError):
        return None
    elapsed = (updated - started).total_seconds()
    d["eta_s"] = elapsed / done * (total - done) if d.get("state") == "running" and done > 0 else None
    d["silent_s"] = (now - updated).total_seconds()
    d["stale"] = d.get("state") == "running" and d["silent_s"] > STALE_SECONDS
    return d
