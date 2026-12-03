"""Structured JSON logging and webhook alerts.

Every log line is one JSON object, so it can be grepped, loaded into pandas
or shipped to a log service without parsing free text:

    {"ts": "2026-11-28T14:30:00+00:00", "level": "WARNING", "bot": "MES",
     "event": "breaker_trip", "reason": "daily_loss", "equity": 97950.0}

``WebhookAlerter`` POSTs warnings and errors to a URL (Discord, Slack,
ntfy.sh, a Telegram bridge...). The URL comes from an environment variable,
never from code, and a failed webhook is logged but never crashes the bot.
"""

from __future__ import annotations

import json
import logging
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable, Optional

_LEVELS = {"debug": logging.DEBUG, "info": logging.INFO, "warning": logging.WARNING,
           "error": logging.ERROR, "critical": logging.CRITICAL}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        out = {"ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
               "level": record.levelname, "logger": record.name}
        out.update(getattr(record, "fields", {}) or {"message": record.getMessage()})
        return json.dumps(out, default=str)


def json_logger(name: str, stream=None, level: int = logging.INFO) -> logging.Logger:
    log = logging.getLogger(name)
    if not any(isinstance(h.formatter, JsonFormatter) for h in log.handlers):
        h = logging.StreamHandler(stream)
        h.setFormatter(JsonFormatter())
        log.addHandler(h)
    log.setLevel(level)
    log.propagate = False
    return log


class WebhookAlerter:
    """POST ``{"text": ..., **fields}`` as JSON. ``post`` is injectable for tests."""

    def __init__(self, url: Optional[str], min_level: str = "warning", timeout: float = 3.0,
                 post: Optional[Callable[[str, bytes], None]] = None) -> None:
        self.url, self.min_level, self.timeout = url, _LEVELS[min_level], timeout
        self._post = post or self._http_post
        self.failures = 0

    def _http_post(self, url: str, body: bytes) -> None:
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=self.timeout).close()

    def send(self, level: str, text: str, /, **fields: Any) -> bool:
        if not self.url or _LEVELS[level] < self.min_level:
            return False
        try:
            self._post(self.url, json.dumps({"text": text, "level": level, **fields}, default=str).encode())
            return True
        except Exception:  # noqa: BLE001 - alerts must never take the bot down
            self.failures += 1
            return False


class Reporter:
    """One call that logs JSON, records the event in SQLite and alerts."""

    def __init__(self, bot: str, store, logger: Optional[logging.Logger] = None,
                 alerter: Optional[WebhookAlerter] = None, notifier=None) -> None:
        self.bot, self.store = bot, store
        self.log = logger or json_logger(f"quant_lab.live.{bot}")
        self.alerter = alerter or WebhookAlerter(None)
        # Anything with notify(bot, event, level, fields), e.g. TelegramNotifier.
        self.notifier = notifier

    def __call__(self, event: str, level: str = "info", /, **fields: Any) -> None:
        self.log.log(_LEVELS[level], event, extra={"fields": {"bot": self.bot, "event": event, **fields}})
        self.store.log_event(event, level, **fields)
        self.alerter.send(level, f"[{self.bot}] {event}", **fields)
        if self.notifier is not None:
            try:
                self.notifier.notify(self.bot, event, level, fields)
            except Exception:  # noqa: BLE001 - alerts must never take the bot down
                pass
