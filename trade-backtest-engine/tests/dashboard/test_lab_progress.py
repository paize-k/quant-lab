import json
from datetime import datetime, timedelta, timezone

from quant_lab.research import lab_progress as LP


def test_progress_round_trip_and_eta(tmp_path):
    f = tmp_path / "p.json"
    p = LP.LabProgress("orb-ema-filter", total=10, path=f)
    p.advance(4, stage="Discovery")
    d = LP.read(f)
    assert d["idea"] == "orb-ema-filter" and d["done"] == 4 and d["total"] == 10
    assert d["pct"] == 0.4 and d["stage"] == "Discovery" and not d["stale"]
    assert d["eta_s"] is not None and d["eta_s"] >= 0
    p.advance(100)                               # never past the total
    assert LP.read(f)["done"] == 10
    p.finish()
    d = LP.read(f)
    assert d["state"] == "done" and d["eta_s"] is None


def test_stale_and_missing(tmp_path):
    assert LP.read(tmp_path / "nope.json") is None
    f = tmp_path / "p.json"
    old = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat()
    f.write_text(json.dumps({"idea": "x", "total": 5, "done": 2, "state": "running",
                             "started": old, "updated": old, "stage": ""}))
    assert LP.read(f)["stale"] is True
    f.write_text("{not json")
    assert LP.read(f) is None



def test_dashboard_shows_progress_bar_for_the_idea_being_tested(tmp_path, monkeypatch):
    import pytest
    at_mod = pytest.importorskip("streamlit.testing.v1")
    from pathlib import Path
    from quant_lab.research import search_log as SL
    root = Path(__file__).resolve().parents[2]
    testing = [s for s in SL.load(SL.default_path(root)).strategies if s["status"] == SL.TESTING]
    if not testing:
        pytest.skip("no idea marked testing in the shipped log")
    f = tmp_path / "p.json"
    monkeypatch.setattr(LP, "DEFAULT_PATH", f)
    LP.LabProgress(testing[0]["id"], total=40, path=f).advance(10, stage="Discovery")
    at = at_mod.AppTest.from_file(str(root / "src" / "quant_lab" / "dashboard" / "app.py"), default_timeout=60)
    at.run()
    assert not at.exception
    text = " ".join(h.value for h in at.get("html")) + " ".join(m.value for m in at.markdown)
    assert "10 of 40 backtest runs" in text and 'role="progressbar"' in text
