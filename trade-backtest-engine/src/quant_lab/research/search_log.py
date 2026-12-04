"""The strategy-search log: one JSON file listing every strategy idea, where
it is in the pipeline and what the test found.

    docs/strategy_search.json        the data (in git, so every change is reviewed)
    python log_strategy.py ...       the safe way to change it (validates, logs activity)
    dashboard -> Strategy search     the picture

Statuses move left to right::

    queued -> testing -> no_edge | weak | promising | credible
          \\-> blocked (waiting on data or on another result)

A tested idea can also be put on a **paper forward test** (``paper``): a live
bot trades one frozen setting on a practice account. That is a separate field,
not a status, so the backtest verdict stays as it was until the forward test
is judged and a new ``result`` is recorded.

The grades are the same bar as ``strategy_lab.grade``: Credible = walk-forward
Sharpe > 0.5, deflated Sharpe > 0.9 and PBO < 0.3; Promising = walk-forward
Sharpe > 0.3 and PBO < 0.5; Weak = walk-forward Sharpe > 0; otherwise No edge.

Plain JSON (standard library only) so nothing new needs installing; keys
are written in a fixed order so a git diff shows exactly what changed.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

SCHEMA = 1
DEFAULT_PATH = Path("docs") / "strategy_search.json"

QUEUED, TESTING, BLOCKED = "queued", "testing", "blocked"
NO_EDGE, WEAK, PROMISING, CREDIBLE = "no_edge", "weak", "promising", "credible"
PIPELINE = (QUEUED, TESTING, BLOCKED)          # not decided yet
VERDICTS = (NO_EDGE, WEAK, PROMISING, CREDIBLE)  # tested, worst to best
STATUSES = PIPELINE + VERDICTS
LABELS = {QUEUED: "Queued", TESTING: "Testing", BLOCKED: "Blocked", NO_EDGE: "No edge",
          WEAK: "Weak", PROMISING: "Promising", CREDIBLE: "Credible"}

# metric key -> (label, help). All optional: a test may not produce every one.
METRICS = {
    "wf_sharpe": ("WF Sharpe", "walk-forward Sharpe after costs, on years the settings never saw"),
    "deflated_sharpe": ("Deflated Sharpe", "probability the Sharpe is real after counting every setting tried (want > 0.9)"),
    "pbo": ("PBO", "probability of backtest overfitting: how often the in-sample winner lands in the bottom half out of sample (want < 0.3)"),
    "trades_per_week": ("Trades / week", "average number of trades a week"),
    "net_return_pct_yr": ("Net return / yr %", "walk-forward return a year after spreads, fees and swaps"),
}
FIELDS = ("id", "name", "status", "source", "added", "tested", "data", "why", "rank", "metrics",
          "note", "pr", "report", "paper")
OPTIONAL = ("paper",)   # only written when set, so older entries stay as they were
PAPER_FIELDS = ("since", "until", "setting", "instruments", "bot", "pr")


class SearchLogError(ValueError):
    pass


def grade(metrics: Dict[str, Optional[float]]) -> str:
    """Same thresholds as strategy_lab.grade; a missing DSR/PBO counts as failing it."""
    s = metrics.get("wf_sharpe")
    dsr, pbo = metrics.get("deflated_sharpe"), metrics.get("pbo")
    if s is None:
        raise SearchLogError("can't grade without a walk-forward Sharpe (--wf-sharpe)")
    if s > 0.5 and dsr is not None and dsr > 0.9 and pbo is not None and pbo < 0.3:
        return CREDIBLE
    if s > 0.3 and pbo is not None and pbo < 0.5:
        return PROMISING
    return WEAK if s > 0 else NO_EDGE


def now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


@dataclass
class SearchLog:
    strategies: List[Dict[str, Any]] = field(default_factory=list)
    activity: List[Dict[str, Any]] = field(default_factory=list)
    about: str = ""

    # ---------------------------------------------------------------- reading
    def get(self, sid: str) -> Dict[str, Any]:
        for s in self.strategies:
            if s["id"] == sid:
                return s
        raise SearchLogError(f"no strategy with id {sid!r}; ids: {', '.join(s['id'] for s in self.strategies)}")

    def tested(self) -> List[Dict[str, Any]]:
        """Decided ideas, newest test first."""
        done = [s for s in self.strategies if s["status"] in VERDICTS]
        return sorted(done, key=lambda s: (s.get("tested") or "", s["id"]), reverse=True)

    def queue(self) -> List[Dict[str, Any]]:
        """Undecided ideas: testing first, then queued by rank, blocked last."""
        order = {TESTING: 0, QUEUED: 1, BLOCKED: 2}
        q = [s for s in self.strategies if s["status"] in PIPELINE]
        return sorted(q, key=lambda s: (order[s["status"]], s.get("rank") or 999, s.get("added") or "", s["id"]))

    def on_paper(self) -> List[Dict[str, Any]]:
        """Ideas with a paper forward test running now, oldest first."""
        live = [s for s in self.strategies if s.get("paper") and not s["paper"].get("until")]
        return sorted(live, key=lambda s: (s["paper"]["since"], s["id"]))

    def counts(self) -> Dict[str, int]:
        c = {k: 0 for k in STATUSES}
        for s in self.strategies:
            c[s["status"]] += 1
        return c

    def last_activity(self) -> Optional[str]:
        return max((a["ts"] for a in self.activity), default=None)

    # ---------------------------------------------------------------- writing
    def _log(self, sid: str, text: str, ts: Optional[str] = None) -> None:
        self.activity.append({"ts": ts or now_iso(), "id": sid, "text": text})

    def queue_idea(self, sid: str, name: str, *, source: str = "", data: str = "", why: str = "",
                   rank: Optional[int] = None, status: str = QUEUED, today: Optional[str] = None) -> Dict[str, Any]:
        if any(s["id"] == sid for s in self.strategies):
            raise SearchLogError(f"id {sid!r} already exists; use update/result instead")
        if status not in PIPELINE:
            raise SearchLogError(f"a new idea starts as one of {PIPELINE}")
        s = {"id": sid, "name": name, "status": status, "source": source,
             "added": today or date.today().isoformat(), "tested": None, "data": data, "why": why,
             "rank": rank, "metrics": {}, "note": "", "pr": None, "report": None}
        self.strategies.append(s)
        self._log(sid, f"Queued: {name}" if status == QUEUED else f"Added as {LABELS[status].lower()}: {name}")
        validate_strategy(s)
        return s

    def set_status(self, sid: str, status: str, note: str = "") -> Dict[str, Any]:
        if status not in PIPELINE:
            raise SearchLogError(f"use `result` to record a verdict; status must be one of {PIPELINE}")
        s = self.get(sid)
        s["status"] = status
        if note:
            s["note"] = note
        self._log(sid, {TESTING: "Started testing", QUEUED: "Back in the queue",
                        BLOCKED: "Blocked"}[status] + (f": {note}" if note else ""))
        return s

    def record_result(self, sid: str, metrics: Dict[str, Optional[float]], *, status: str = "auto",
                      note: str = "", pr: Optional[int] = None, report: Optional[str] = None,
                      data: Optional[str] = None, today: Optional[str] = None) -> Dict[str, Any]:
        s = self.get(sid)
        m = {**s.get("metrics", {}), **{k: v for k, v in metrics.items() if v is not None}}
        unknown = set(m) - set(METRICS)
        if unknown:
            raise SearchLogError(f"unknown metrics {sorted(unknown)}; known: {list(METRICS)}")
        verdict = grade(m) if status == "auto" else status
        if verdict not in VERDICTS:
            raise SearchLogError(f"a result's status must be 'auto' or one of {VERDICTS}")
        s.update(status=verdict, metrics=m, tested=today or date.today().isoformat(), rank=None)
        for k, v in (("note", note), ("pr", pr), ("report", report), ("data", data)):
            if v:
                s[k] = v
        bits = [f"WF Sharpe {m['wf_sharpe']:+.2f}"] if m.get("wf_sharpe") is not None else []
        bits += [f"DSR {m['deflated_sharpe']:.2f}"] if m.get("deflated_sharpe") is not None else []
        bits += [f"PBO {m['pbo']:.2f}"] if m.get("pbo") is not None else []
        self._log(sid, f"Result: {LABELS[verdict].lower()}" + (f" ({', '.join(bits)})" if bits else ""))
        validate_strategy(s)
        return s

    def start_paper(self, sid: str, *, setting: str, instruments: str, bot: str = "", pr: Optional[int] = None,
                    note: str = "", today: Optional[str] = None) -> Dict[str, Any]:
        s = self.get(sid)
        if s["status"] not in VERDICTS:
            raise SearchLogError(f"{sid}: record a backtest result before a paper forward test")
        if s.get("paper") and not s["paper"].get("until"):
            raise SearchLogError(f"{sid}: a paper test is already running (since {s['paper']['since']})")
        if not setting or not instruments:
            raise SearchLogError("a paper test needs the frozen --setting and the --instruments it trades")
        s["paper"] = {"since": today or date.today().isoformat(), "until": None, "setting": setting,
                      "instruments": instruments, "bot": bot or None, "pr": pr}
        if note:
            s["note"] = note
        self._log(sid, f"Paper forward test started: {setting} on {instruments}")
        validate_strategy(s)
        return s

    def stop_paper(self, sid: str, note: str = "", today: Optional[str] = None) -> Dict[str, Any]:
        s = self.get(sid)
        if not s.get("paper") or s["paper"].get("until"):
            raise SearchLogError(f"{sid}: no paper test is running")
        s["paper"]["until"] = today or date.today().isoformat()
        if note:
            s["note"] = note
        self._log(sid, "Paper forward test stopped" + (f": {note}" if note else ""))
        validate_strategy(s)
        return s

    # ---------------------------------------------------------------- disk
    def to_json(self) -> str:
        def row(s):
            out = {k: s.get(k) for k in FIELDS if not (k in OPTIONAL and s.get(k) is None)}
            if out.get("paper"):
                out["paper"] = {k: out["paper"].get(k) for k in PAPER_FIELDS}
            return out
        doc = {"schema": SCHEMA, "about": self.about,
               "strategies": [row(s) for s in self.strategies],
               "activity": sorted(self.activity, key=lambda a: a["ts"])}
        return json.dumps(doc, indent=2, ensure_ascii=False) + "\n"


def validate_strategy(s: Dict[str, Any]) -> None:
    sid = s.get("id") or "?"
    for k in ("id", "name", "status"):
        if not s.get(k):
            raise SearchLogError(f"{sid}: missing {k!r}")
    if s["status"] not in STATUSES:
        raise SearchLogError(f"{sid}: status {s['status']!r} is not one of {STATUSES}")
    if s["status"] in VERDICTS and not s.get("tested"):
        raise SearchLogError(f"{sid}: a tested idea needs a 'tested' date")
    for k, v in (s.get("metrics") or {}).items():
        if k not in METRICS:
            raise SearchLogError(f"{sid}: unknown metric {k!r}")
        if v is not None and not isinstance(v, (int, float)):
            raise SearchLogError(f"{sid}: metric {k} must be a number, got {v!r}")
    for k in ("added", "tested"):
        if s.get(k):
            date.fromisoformat(s[k])
    paper = s.get("paper")
    if paper is not None:
        if not isinstance(paper, dict) or not paper.get("since"):
            raise SearchLogError(f"{sid}: 'paper' needs at least a 'since' date")
        unknown = set(paper) - set(PAPER_FIELDS)
        if unknown:
            raise SearchLogError(f"{sid}: unknown paper fields {sorted(unknown)}")
        for k in ("since", "until"):
            if paper.get(k):
                date.fromisoformat(paper[k])


def parse(text: str) -> SearchLog:
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as e:
        raise SearchLogError(f"not valid JSON: {e}") from e
    if doc.get("schema") != SCHEMA:
        raise SearchLogError(f"unsupported schema {doc.get('schema')!r} (expected {SCHEMA})")
    log = SearchLog(strategies=doc.get("strategies", []), activity=doc.get("activity", []),
                    about=doc.get("about", ""))
    seen = set()
    for s in log.strategies:
        s.setdefault("metrics", {})
        validate_strategy(s)
        if s["id"] in seen:
            raise SearchLogError(f"duplicate id {s['id']!r}")
        seen.add(s["id"])
    for a in log.activity:
        if not a.get("ts") or not a.get("text"):
            raise SearchLogError(f"activity entry needs ts and text: {a}")
    return log


def default_path(workdir: Path) -> Path:
    return Path(os.environ.get("QL_SEARCH_LOG") or Path(workdir) / DEFAULT_PATH)


def load(path: Path) -> SearchLog:
    return parse(Path(path).read_text(encoding="utf-8"))


def save(log: SearchLog, path: Path) -> None:
    """Write atomically, so the dashboard never reads half a file."""
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(log.to_json(), encoding="utf-8", newline="\n")
    os.replace(tmp, path)
