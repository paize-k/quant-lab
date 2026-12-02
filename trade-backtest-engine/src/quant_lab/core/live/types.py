"""Data types shared by every live broker adapter and the live bot.

A *bracket* here is one entry plus its protective orders, all resting at the
broker ("server side"), so the position stays protected even if the bot
process dies. To scale out, a bracket is split into **legs**: each leg is its
own one-cancels-other (OCA) pair of stop + target for part of the quantity.

    entry 4 contracts, stop 4990
      leg 1: 2 contracts, target 5015 (the 1.5R scale-out)  -- OCA with its stop
      leg 2: 2 contracts, target 5030 (the strategy target) -- OCA with its stop

When leg 1's target fills, its stop is cancelled by the broker (OCA) and the
bot moves leg 2's stop to breakeven. Every broker can express this, which is
why the design uses legs rather than broker-specific "reduce" OCA types.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from quant_lab.core.types import OrderType


class FillKind(str, Enum):
    ENTRY = "entry"
    STOP = "stop"
    TARGET = "target"
    CLOSE = "close"          # bot-requested market close (signal, flatten, kill switch)


@dataclass(frozen=True)
class Leg:
    qty: float
    target: Optional[float] = None


@dataclass(frozen=True)
class BracketRequest:
    """Ask the broker for an entry with server-side stop and targets."""

    client_id: str
    symbol: str
    side: int                       # +1 buy, -1 sell
    order_type: OrderType
    stop: float
    legs: List[Leg]
    entry_price: Optional[float] = None   # STOP/LIMIT entries
    tag: str = ""
    ref_price: Optional[float] = None     # the price the bot sized from (last bid/ask close)

    @property
    def qty(self) -> float:
        return sum(l.qty for l in self.legs)

    def __post_init__(self) -> None:
        if self.side not in (1, -1):
            raise ValueError("side must be +1 or -1")
        if not self.legs or any(l.qty <= 0 for l in self.legs):
            raise ValueError("a bracket needs at least one leg with qty > 0")
        if self.order_type is not OrderType.MARKET and self.entry_price is None:
            raise ValueError("STOP/LIMIT entries need entry_price")


@dataclass(frozen=True)
class Fill:
    """One execution reported by the broker."""

    client_id: str                  # the bracket it belongs to
    leg: Optional[int]              # leg index (None for the entry or a full close)
    kind: FillKind
    side: int                       # direction of *this* execution (+1 buy, -1 sell)
    qty: float
    price: float
    ts: datetime
    fee: float = 0.0
    broker_id: str = ""
    realized_pnl: Optional[float] = None   # broker-reported P&L in account currency, if any

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["kind"] = self.kind.value
        d["ts"] = self.ts.isoformat()
        return d


@dataclass(frozen=True)
class BrokerPosition:
    symbol: str
    qty: float                      # signed: + long, - short
    avg_price: float


@dataclass(frozen=True)
class AccountSnapshot:
    balance: float                  # realised cash
    equity: float                   # balance + unrealised P&L (NAV)
    currency: str = "USD"


@dataclass
class WorkingBracket:
    """What the bot believes is resting at the broker for one bracket."""

    client_id: str
    symbol: str
    side: int
    stop: float
    legs: List[Leg]
    entry_filled: bool = False
    entry_price: Optional[float] = None
    open_legs: List[int] = field(default_factory=list)


def merge_entry_fills(fills: List[Fill]) -> List[Fill]:
    """Brokers that need one order per leg (IB, OANDA) report a bracket's
    entry as several executions. Merge them into one ENTRY fill per bracket
    at the quantity-weighted average price."""
    out: List[Fill] = []
    for f in fills:
        prev = next((x for x in out if x.kind is FillKind.ENTRY and x.client_id == f.client_id), None)
        if f.kind is FillKind.ENTRY and prev is not None:
            q = prev.qty + f.qty
            out[out.index(prev)] = Fill(f.client_id, None, FillKind.ENTRY, f.side, q,
                                        (prev.price * prev.qty + f.price * f.qty) / q, f.ts,
                                        prev.fee + f.fee, prev.broker_id)
        else:
            out.append(f)
    return out
