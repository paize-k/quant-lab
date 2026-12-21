"""Password check for the phone dashboard (pure functions, no Streamlit).

The password lives in ``.env`` as ``QL_DASHBOARD_PASSWORD``; it is never
shown, logged or put in a URL. After a correct password the page URL gets a
*remember key* (``?key=...``): an HMAC of a fixed label made with the
password. A phone bookmark or "Add to Home Screen" icon then opens straight in.
The key can't be turned back into the password, and changing the password in
``.env`` makes every old key stop working.

Comparisons use ``hmac.compare_digest`` so the time a wrong guess takes says
nothing about how close it was.
"""

from __future__ import annotations

import hashlib
import hmac
from typing import Optional

MIN_LENGTH = 10
_LABEL = b"quant-lab dashboard remember-key v1"


def password_ok(given: Optional[str], expected: Optional[str]) -> bool:
    if not given or not expected:
        return False
    return hmac.compare_digest(given.encode(), expected.encode())


def remember_key(password: str) -> str:
    return hmac.new(password.encode(), _LABEL, hashlib.sha256).hexdigest()[:32]


def key_ok(key: Optional[str], password: Optional[str]) -> bool:
    if not key or not password:
        return False
    return hmac.compare_digest(key.encode(), remember_key(password).encode())


def weak_reason(password: Optional[str]) -> Optional[str]:
    """Why a password is not good enough to expose the dashboard, or None."""
    if not password:
        return "QL_DASHBOARD_PASSWORD is not set in .env"
    if len(password) < MIN_LENGTH:
        return f"QL_DASHBOARD_PASSWORD is shorter than {MIN_LENGTH} characters"
    return None
