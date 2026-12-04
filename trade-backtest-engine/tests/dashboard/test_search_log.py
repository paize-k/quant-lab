"""Strategy-search log: grading, the queue -> testing -> result flow, file
validation, the CLI, and the dashboard tab rendering the shipped file."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from quant_lab.research import search_log as S

ROOT = Path(__file__).resolve().parents[2]
SHIPPED = ROOT / "docs" / "strategy_search.json"


@pytest.mark.parametrize("m, want", [
    ({"wf_sharpe": 0.6, "deflated_sharpe": 0.95, "pbo": 0.2}, S.CREDIBLE),
    ({"wf_sharpe": 0.6, "deflated_sharpe": 0.5, "pbo": 0.2}, S.PROMISING),   # DSR too low for credible
    ({"wf_sharpe": 0.4, "pbo": 0.4}, S.PROMISING),
    ({"wf_sharpe": 0.4}, S.WEAK),                                          # no PBO -> can't be promising
    ({"wf_sharpe": 0.4, "pbo": 0.8}, S.WEAK),
    ({"wf_sharpe": -0.2, "pbo": 0.1}, S.NO_EDGE),
])
def test_grade_matches_strategy_lab_thresholds(m, want):
    assert S.grade(m) == want


def test_grade_agrees_with_strategy_lab():
    sys.path.insert(0, str(ROOT))
    lab = pytest.importorskip("strategy_lab")
    for m in ({"wf_sharpe": 0.6, "deflated_sharpe": 0.95, "pbo": 0.2}, {"wf_sharpe": 0.35, "deflated_sharpe": 0.1, "pbo": 0.45},
              {"wf_sharpe": 0.1, "deflated_sharpe": 0.1, "pbo": 0.9}, {"wf_sharpe": -1, "deflated_sharpe": 0, "pbo": 0}):
        r = {"wfo_sharpe": m["wf_sharpe"], "dsr": m["deflated_sharpe"], "pbo": m["pbo"]}
        assert S.LABELS[S.grade(m)] == lab.grade(r)


def test_grade_needs_a_sharpe():
    with pytest.raises(S.SearchLogError):
        S.grade({"pbo": 0.1})


def test_queue_start_result_flow_and_round_trip(tmp_path):
    log = S.SearchLog()
    log.queue_idea("orb", "Opening range breakout", source="paper", rank=2, today="2026-12-04")
    log.queue_idea("ibs", "IBS mean reversion", rank=1, today="2026-12-04")
    log.queue_idea("ob", "Order book", status=S.BLOCKED, today="2026-12-04")
    log.set_status("orb", S.TESTING, "downloading")
    assert [s["id"] for s in log.queue()] == ["orb", "ibs", "ob"]   # testing, then rank, blocked last
    s = log.record_result("orb", {"wf_sharpe": 0.35, "pbo": 0.4, "trades_per_week": 3.0}, pr=27,
                          note="ok-ish", today="2026-12-05")
    assert s["status"] == S.PROMISING and s["tested"] == "2026-12-05" and s["rank"] is None
    assert log.counts()[S.PROMISING] == 1 and [x["id"] for x in log.tested()] == ["orb"]
    assert "promising" in log.activity[-1]["text"] and "WF Sharpe +0.35" in log.activity[-1]["text"]
    # a later result keeps metrics it didn't override, and --grade can overrule
    log.record_result("orb", {"deflated_sharpe": 0.2}, status=S.NO_EDGE, today="2026-12-06")
    assert log.get("orb")["metrics"]["wf_sharpe"] == 0.35 and log.get("orb")["status"] == S.NO_EDGE

    path = tmp_path / "log.json"
    S.save(log, path)
    again = S.load(path)
    assert again.to_json() == log.to_json() == path.read_text(encoding="utf-8")


@pytest.mark.parametrize("mutate, msg", [
    (lambda d: d["strategies"].append(dict(d["strategies"][0])), "duplicate"),
    (lambda d: d["strategies"][0].update(status="great"), "status"),
    (lambda d: d["strategies"][0].update(metrics={"sharpe": 1}), "unknown metric"),
    (lambda d: d["strategies"][0].update(metrics={"pbo": "low"}), "number"),
    (lambda d: d["strategies"][0].update(tested=None), "tested"),
    (lambda d: d.update(schema=99), "schema"),
])
def test_bad_files_are_rejected(mutate, msg):
    doc = json.loads(SHIPPED.read_text(encoding="utf-8"))
    doc["strategies"].sort(key=lambda s: s["status"] not in S.VERDICTS)   # first one is tested
    mutate(doc)
    with pytest.raises(S.SearchLogError, match=msg):
        S.parse(json.dumps(doc))


def test_errors_for_wrong_moves():
    log = S.SearchLog()
    log.queue_idea("a", "A")
    with pytest.raises(S.SearchLogError, match="already exists"):
        log.queue_idea("a", "A again")
    with pytest.raises(S.SearchLogError, match="result"):
        log.set_status("a", S.WEAK)
    with pytest.raises(S.SearchLogError, match="no strategy"):
        log.set_status("zzz", S.TESTING)


def test_shipped_file_is_valid_and_has_a_queue():
    log = S.load(SHIPPED)
    assert log.tested() and log.queue()
    assert S.load(SHIPPED).to_json() == SHIPPED.read_text(encoding="utf-8"), \
        "edit the file with log_strategy.py so it stays in canonical form"


def test_cli_end_to_end(tmp_path):
    f = tmp_path / "s.json"
    shutil.copy(SHIPPED, f)
    run = lambda *a: subprocess.run([sys.executable, str(ROOT / "log_strategy.py"), "--file", str(f), *a],
                                    capture_output=True, text=True)
    assert run("queue", "new-idea", "A new idea", "--rank", "9", "--source", "test").returncode == 0
    assert run("start", "new-idea").returncode == 0
    r = run("result", "new-idea", "--wf-sharpe", "0.7", "--dsr", "0.95", "--pbo", "0.1", "--trades-week", "2")
    assert r.returncode == 0 and "Credible" in r.stdout
    assert S.load(f).get("new-idea")["metrics"]["trades_per_week"] == 2
    bad = run("result", "no-such-id", "--wf-sharpe", "1")
    assert bad.returncode == 2 and "no strategy" in bad.stderr
    assert run("check").returncode == 0 and "new-idea" in run("list").stdout


def test_dashboard_tab_renders_shipped_file():
    at_mod = pytest.importorskip("streamlit.testing.v1")
    at = at_mod.AppTest.from_file(str(ROOT / "src" / "quant_lab" / "dashboard" / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown) + " ".join(h.value for h in at.get("html"))
    assert "Strategy search" in text and "Credible edges found" in text
