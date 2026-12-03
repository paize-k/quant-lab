import io
from datetime import datetime, timezone

import pytest

from quant_lab.core.live.alerts import json_logger

UTC = timezone.utc
T0 = datetime(2026, 3, 3, 14, 0, tzinfo=UTC)   # Tuesday


@pytest.fixture(autouse=True)
def quiet_logs(monkeypatch):
    """Send JSON logs to a buffer instead of the test output."""
    import quant_lab.core.live.alerts as alerts
    buf = io.StringIO()
    monkeypatch.setattr(alerts, "json_logger", lambda name, stream=None, level=20: json_logger(name, buf, level))
    return buf


@pytest.fixture(autouse=True)
def no_retry_waits(monkeypatch):
    """OANDA client retries wait for real by default; not in tests."""
    from quant_lab.forex.execution import oanda
    monkeypatch.setattr(oanda.OandaClient, "default_sleep", staticmethod(lambda s: None))
