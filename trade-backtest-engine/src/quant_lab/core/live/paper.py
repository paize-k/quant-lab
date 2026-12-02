"""A paper broker that plays the role of the exchange/broker *server*.

It holds resting brackets and fills them against each new bar using the same
``ExecutionModel`` the backtester uses (futures: tick slippage and per-side
fees; forex: bid/ask spread and commission). Fill rules match the backtester:

* a bot-requested close and a market entry fill at the next bar's open;
* stop/limit entries fill only if the bar trades through them;
* stops are checked before targets (pessimistic), and a gap through a stop
  fills at the open; on the bar a stop entry fills only the stop is checked;
* an entry whose stop is already through the fill price is rejected.

So a strategy run through the live bot on paper should produce the same
trades as the backtest, apart from position size (live sizes from the last
close, the backtest from the actual fill). ``tests/core/test_live_bot.py``
checks this parity.

State can be saved to a JSON file, so a restarted paper "server" still has
its positions, just like a real broker.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from quant_lab.core.engine import _trigger_price, quote
from quant_lab.core.live.broker import BrokerAdapter, BrokerError
from quant_lab.core.live.types import (
    AccountSnapshot, BracketRequest, BrokerPosition, Fill, FillKind,
)
from quant_lab.core.types import Bar, OrderType, Position, Side, Signal, SignalAction


class PaperBroker(BrokerAdapter):
    name = "paper"

    def __init__(self, model: Any, initial_balance: float = 100_000.0, currency: str = "USD",
                 state_path: Optional[Union[str, Path]] = None) -> None:
        self.model = model
        self.balance = initial_balance
        self.currency = currency
        self.state_path = Path(state_path) if state_path else None
        self._b: Dict[str, Dict[str, Any]] = {}
        self._fills: List[Fill] = []
        self._last: Dict[str, Bar] = {}
        if self.state_path and self.state_path.exists():
            self._load()

    # ------------------------------------------------------------ queries
    def account(self) -> AccountSnapshot:
        unreal = 0.0
        for b in self._b.values():
            if b["status"] == "filled" and b["symbol"] in self._last:
                bar = self._last[b["symbol"]]
                unreal += self.model.pnl(b["entry_px"], bar.close, _open_qty(b), b["side"], bar)
        return AccountSnapshot(self.balance, self.balance + unreal, self.currency)

    def positions(self) -> List[BrokerPosition]:
        agg: Dict[str, List[float]] = {}
        for b in self._b.values():
            if b["status"] == "filled":
                q = _open_qty(b) * b["side"]
                s = agg.setdefault(b["symbol"], [0.0, 0.0])
                s[0] += q
                s[1] += q * b["entry_px"]
        return [BrokerPosition(sym, q, (n / q) if q else 0.0) for sym, (q, n) in agg.items() if q]

    def working_brackets(self) -> List[str]:
        return [cid for cid, b in self._b.items() if b["status"] in ("working", "filled")]

    def poll_fills(self) -> List[Fill]:
        out, self._fills = self._fills, []
        return out

    # ------------------------------------------------------------ orders
    def place_bracket(self, req: BracketRequest) -> None:
        if req.client_id in self._b:
            return  # idempotent
        self._b[req.client_id] = {
            "client_id": req.client_id, "symbol": req.symbol, "side": req.side,
            "order_type": req.order_type.value, "entry_price": req.entry_price, "stop": req.stop,
            "tag": req.tag, "status": "working", "entry_px": None, "entry_ts": None,
            "by_stop": False, "close_requested": False,
            "legs": [{"qty": l.qty, "target": l.target, "stop": req.stop, "open": True} for l in req.legs],
        }
        self._save()

    def modify_stop(self, client_id: str, new_stop: float) -> None:
        b = self._get(client_id)
        for leg in b["legs"]:
            if leg["open"]:
                leg["stop"] = new_stop
        self._save()

    def cancel_bracket(self, client_id: str) -> None:
        b = self._get(client_id)
        if b["status"] == "working":
            b["status"] = "cancelled"
        elif b["status"] == "filled":
            raise BrokerError("bracket is filled: use close_bracket")
        self._save()

    def close_bracket(self, client_id: str) -> None:
        b = self._get(client_id)
        if b["status"] == "working":
            b["status"] = "cancelled"
        elif b["status"] == "filled":
            b["close_requested"] = True
        self._save()

    # ---------------------------------------------------- the "exchange"
    def on_bar(self, bar: Bar) -> None:
        """Advance the simulated market by one closed bar."""
        m, prev = self.model, self._last.get(bar.symbol)
        for b in [b for b in self._b.values() if b["symbol"] == bar.symbol]:
            if b["status"] == "filled" and prev is not None:
                pos = Position(side=Side(b["side"]), quantity=_open_qty(b), entry_price=b["entry_px"])
                self.balance += m.carry(pos, prev, bar)
            if b["status"] == "filled" and b["close_requested"]:
                ref = quote(m, -b["side"], bar).open
                for i, leg in enumerate(b["legs"]):
                    if leg["open"]:
                        self._exit(b, i, ref, bar, FillKind.CLOSE, OrderType.MARKET)
                continue
            entered_by_stop = False
            if b["status"] == "working":
                entered_by_stop = self._try_entry(b, bar)
            if b["status"] == "filled":
                self._intrabar(b, bar, entered_by_stop)
        self._last[bar.symbol] = bar
        self._save()

    def _try_entry(self, b: Dict[str, Any], bar: Bar) -> bool:
        m, side = self.model, b["side"]
        otype = OrderType(b["order_type"])
        sig = Signal(SignalAction.ENTER_LONG if side > 0 else SignalAction.ENTER_SHORT,
                     order_type=otype, entry_price=b["entry_price"])
        ref = _trigger_price(sig, side, quote(m, side, bar))
        if ref is None:
            return False
        px = m.fill_price(side, ref, bar, otype)
        if (side > 0 and b["stop"] >= px) or (side < 0 and b["stop"] <= px):
            b["status"] = "rejected"   # gapped through the stop: no trade
            return False
        qty = sum(l["qty"] for l in b["legs"])
        fee = m.fees(qty, px, bar)
        self.balance -= fee
        b.update(status="filled", entry_px=px, entry_ts=bar.ts.isoformat())
        self._fills.append(Fill(b["client_id"], None, FillKind.ENTRY, side, qty, px, bar.ts, fee))
        return otype is not OrderType.MARKET

    def _intrabar(self, b: Dict[str, Any], bar: Bar, entered_by_stop: bool) -> None:
        side = b["side"]
        long = side > 0
        q = quote(self.model, -side, bar)
        first_bar = b["entry_ts"] == bar.ts.isoformat()
        for i, leg in enumerate(b["legs"]):
            if not leg["open"]:
                continue
            stop = leg["stop"]
            if (q.low <= stop) if long else (q.high >= stop):
                gap = (q.open < stop) if long else (q.open > stop)
                self._exit(b, i, q.open if gap and not first_bar else stop, bar, FillKind.STOP, OrderType.STOP)
                continue
            if entered_by_stop or leg["target"] is None:
                continue
            t = leg["target"]
            if (q.high >= t) if long else (q.low <= t):
                self._exit(b, i, max(t, q.open) if long else min(t, q.open), bar,
                           FillKind.TARGET, OrderType.LIMIT)

    def _exit(self, b: Dict[str, Any], i: int, ref: float, bar: Bar, kind: FillKind,
              otype: OrderType) -> None:
        m, leg, side = self.model, b["legs"][i], b["side"]
        px = m.fill_price(-side, ref, bar, otype)
        fee = m.fees(leg["qty"], px, bar)
        self.balance += m.pnl(b["entry_px"], px, leg["qty"], side, bar) - fee
        leg["open"] = False   # OCA: the sibling stop/target of this leg is cancelled
        self._fills.append(Fill(b["client_id"], i, kind, -side, leg["qty"], px, bar.ts, fee))
        if not any(l["open"] for l in b["legs"]):
            b["status"] = "done"

    # ---------------------------------------------------------- helpers
    def _get(self, client_id: str) -> Dict[str, Any]:
        if client_id not in self._b:
            raise BrokerError(f"unknown bracket {client_id}")
        return self._b[client_id]

    def _save(self) -> None:
        if self.state_path:
            data = {"balance": self.balance, "brackets": self._b,
                    "fills": [f.to_dict() for f in self._fills],
                    "last": {k: _bar_dict(v) for k, v in self._last.items()}}
            tmp = self.state_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data))
            tmp.replace(self.state_path)   # atomic rename: never a half-written file

    def _load(self) -> None:
        data = json.loads(self.state_path.read_text())
        self.balance, self._b = data["balance"], data["brackets"]
        self._fills = [Fill(**{**f, "kind": FillKind(f["kind"]), "ts": datetime.fromisoformat(f["ts"])})
                       for f in data["fills"]]
        self._last = {k: Bar(**{**v, "ts": datetime.fromisoformat(v["ts"])}) for k, v in data["last"].items()}


def _open_qty(b: Dict[str, Any]) -> float:
    return sum(l["qty"] for l in b["legs"] if l["open"])


def _bar_dict(bar: Bar) -> Dict[str, Any]:
    return {f: (getattr(bar, f).isoformat() if f == "ts" else getattr(bar, f)) for f in Bar.__dataclass_fields__}
