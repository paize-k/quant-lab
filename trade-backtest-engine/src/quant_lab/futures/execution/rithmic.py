"""Rithmic adapter: placeholder.

Rithmic is the backup route for futures. It is not wired up yet because API
access needs onboarding through a futures commission merchant (FCM) and
Rithmic's conformance test before any order can be sent, and the paper
"Rithmic Test" environment credentials come from that process.

When you have credentials, implement ``BrokerAdapter`` here. The community
``async_rithmic`` library (R|Protocol over WebSockets) is the likely base.
Rithmic supports native server-side brackets (``BracketOrder`` with
target/stop ticks), so the per-leg design in ``core.live.types`` maps onto
one Rithmic bracket per leg, as with IB.
"""

from __future__ import annotations

from quant_lab.core.live.broker import BrokerAdapter, BrokerError


class RithmicAdapter(BrokerAdapter):
    name = "rithmic"

    def __init__(self, *args, **kwargs) -> None:
        raise BrokerError("Rithmic is not implemented yet: it needs FCM onboarding and a "
                          "conformance test. Use the paper broker or IB Gateway for now.")

    account = positions = working_brackets = poll_fills = None  # type: ignore[assignment]
    place_bracket = modify_stop = cancel_bracket = close_bracket = None  # type: ignore[assignment]
