"""Interactive Brokers adapter via IB Gateway (or TWS), using ``ib_async``.

``ib_async`` is *optional*: it is imported only when ``connect()`` runs, so
the rest of the package works without it. Install with
``pip install ib_async`` and start IB Gateway logged into your paper account
(paper Gateway API port 4002 by default; live is 4001; TWS uses 7497/7496).
In Gateway: Configure > Settings > API > Settings, tick "Enable ActiveX and
Socket Clients" and add 127.0.0.1 to trusted IPs.

How a bracket maps to IB orders
-------------------------------
Each leg becomes one native IB bracket: a parent entry order plus a
take-profit LIMIT child and a stop-loss STOP child. IB treats the two
children of one parent as one-cancels-other and holds them on its servers,
so they stay live if this process dies. ``orderRef`` tags every order with
``<client_id>:L<leg>:<role>`` so fills can be mapped back after a restart.

This adapter is exercised in the tests against a fake ``IB`` object. It has
not yet been run against a real Gateway session: do that on paper first,
and watch the first brackets in TWS.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Set

from quant_lab.core.live.broker import BrokerAdapter, BrokerError
from quant_lab.core.live.feed import DataFeed
from quant_lab.core.live.types import (
    AccountSnapshot, BracketRequest, BrokerPosition, Fill, FillKind, merge_entry_fills,
)
from quant_lab.core.types import Bar, OrderType
from quant_lab.futures.config.contracts import FuturesContractSpec, get_contract
from quant_lab.futures.execution.bot import live_contract_month

ROLE_KIND = {"entry": FillKind.ENTRY, "tp": FillKind.TARGET, "sl": FillKind.STOP, "close": FillKind.CLOSE}
DONE = {"Filled", "Cancelled", "ApiCancelled", "Inactive"}


def _ref(cid: str, leg: int, role: str) -> str:
    return f"{cid}:L{leg}:{role}"


def _parse_ref(ref: str):
    try:
        cid, leg, role = ref.rsplit(":", 2)
        return cid, int(leg[1:]), role
    except (ValueError, AttributeError):
        return None


class IBGatewayAdapter(BrokerAdapter):
    name = "ib_gateway"

    def __init__(self, host: str = "127.0.0.1", port: int = 4002, client_id: int = 17,
                 account: str = "", ib: Any = None, ib_module: Any = None,
                 today: Callable[[], date] = lambda: datetime.now(timezone.utc).date()) -> None:
        self.host, self.port, self.client_id, self.acct = host, port, client_id, account
        self.ib, self._mod, self.today = ib, ib_module, today
        self._contracts: Dict[str, Any] = {}
        self._seen: Set[str] = set()

    # ---------------------------------------------------------- session
    def _lib(self):
        if self._mod is None:
            try:
                import ib_async  # type: ignore
            except ImportError as e:   # pragma: no cover - depends on the environment
                raise BrokerError("ib_async is not installed: pip install ib_async") from e
            self._mod = ib_async
        return self._mod

    def connect(self) -> None:
        lib = self._lib()
        if self.ib is None:
            self.ib = lib.IB()
        if not self.ib.isConnected():
            self.ib.connect(self.host, self.port, clientId=self.client_id)

    def disconnect(self) -> None:
        if self.ib is not None and self.ib.isConnected():
            self.ib.disconnect()

    def contract(self, symbol: str) -> Any:
        if symbol not in self._contracts:
            spec: FuturesContractSpec = get_contract(symbol, profile=None)
            c = self._lib().Future(symbol=symbol, lastTradeDateOrContractMonth=live_contract_month(
                spec, self.today()), exchange=spec.exchange, currency="USD")
            qualified = self.ib.qualifyContracts(c)
            if not qualified:
                raise BrokerError(f"IB could not qualify {symbol}")
            self._contracts[symbol] = qualified[0]
        return self._contracts[symbol]

    # ---------------------------------------------------------- queries
    def account(self) -> AccountSnapshot:
        vals = {v.tag: v for v in self.ib.accountSummary(self.acct) if v.currency in ("USD", "BASE", "")}
        try:
            nav = float(vals["NetLiquidation"].value)
            cash = float(vals.get("TotalCashValue", vals["NetLiquidation"]).value)
        except KeyError as e:
            raise BrokerError(f"account summary missing {e}") from e
        return AccountSnapshot(balance=cash, equity=nav, currency="USD")

    def positions(self) -> List[BrokerPosition]:
        out = []
        for p in self.ib.positions(self.acct) if self.acct else self.ib.positions():
            mult = float(getattr(p.contract, "multiplier", 1) or 1)
            out.append(BrokerPosition(p.contract.symbol, float(p.position), float(p.avgCost) / mult))
        return out

    def _my_trades(self, cid: str) -> List[Any]:
        return [t for t in self.ib.openTrades() if (t.order.orderRef or "").startswith(cid + ":")]

    def working_brackets(self) -> List[str]:
        ids = set()
        for t in self.ib.openTrades():
            p = _parse_ref(t.order.orderRef or "")
            if p and t.orderStatus.status not in DONE:
                ids.add(p[0])
        return sorted(ids)

    # ------------------------------------------------------------ orders
    def place_bracket(self, req: BracketRequest) -> None:
        if self._my_trades(req.client_id):
            return  # idempotent: already at IB
        lib, c = self._lib(), self.contract(req.symbol)
        buy, sell = ("BUY", "SELL") if req.side > 0 else ("SELL", "BUY")
        for i, leg in enumerate(req.legs):
            if req.order_type is OrderType.MARKET:
                parent = lib.MarketOrder(buy, leg.qty)
            elif req.order_type is OrderType.LIMIT:
                parent = lib.LimitOrder(buy, leg.qty, req.entry_price)
            else:
                parent = lib.StopOrder(buy, leg.qty, req.entry_price)
            parent.orderId = self.ib.client.getReqId()
            parent.orderRef, parent.transmit = _ref(req.client_id, i, "entry"), False
            children = []
            if leg.target is not None:
                tp = lib.LimitOrder(sell, leg.qty, leg.target)
                tp.orderRef = _ref(req.client_id, i, "tp")
                children.append(tp)
            sl = lib.StopOrder(sell, leg.qty, req.stop)
            sl.orderRef = _ref(req.client_id, i, "sl")
            children.append(sl)
            for k, o in enumerate(children):
                o.orderId, o.parentId, o.tif = self.ib.client.getReqId(), parent.orderId, "GTC"
                o.transmit = k == len(children) - 1   # last child transmits the whole bracket
            for o in (parent, *children):
                self.ib.placeOrder(c, o)

    def modify_stop(self, client_id: str, new_stop: float) -> None:
        found = False
        for t in self._my_trades(client_id):
            if t.order.orderRef.endswith(":sl") and t.orderStatus.status not in DONE:
                t.order.auxPrice = new_stop
                self.ib.placeOrder(t.contract, t.order)
                found = True
        if not found:
            raise BrokerError(f"no working stop for {client_id}")

    def cancel_bracket(self, client_id: str) -> None:
        for t in self._my_trades(client_id):
            if t.orderStatus.status not in DONE:
                self.ib.cancelOrder(t.order)

    def close_bracket(self, client_id: str) -> None:
        lib = self._lib()
        open_legs = {}
        for t in self._my_trades(client_id):
            p = _parse_ref(t.order.orderRef)
            if p and p[2] == "sl" and t.orderStatus.status not in DONE:
                open_legs[p[1]] = t
        self.cancel_bracket(client_id)
        for leg, t in open_legs.items():
            o = lib.MarketOrder(t.order.action, t.order.totalQuantity)
            o.orderRef = _ref(client_id, leg, "close")
            self.ib.placeOrder(t.contract, o)

    def poll_fills(self) -> List[Fill]:
        out = []
        for f in sorted(self.ib.fills(), key=lambda f: f.time):
            ex = f.execution
            if ex.execId in self._seen:
                continue
            self._seen.add(ex.execId)
            p = _parse_ref(ex.orderRef or "")
            if not p:
                continue   # not ours (manual trade): reconcile will flag the position
            cid, leg, role = p
            fee = float(getattr(f.commissionReport, "commission", 0.0) or 0.0)
            side = 1 if ex.side == "BOT" else -1
            out.append(Fill(cid, None if role == "entry" else leg, ROLE_KIND[role], side,
                            float(ex.shares), float(ex.price), f.time, fee, ex.execId))
        return merge_entry_fills(out)



class IBBarFeed(DataFeed):
    """Closed bars from IB Gateway via ``reqHistoricalData(keepUpToDate=True)``.

    IB keeps the list updated; the last element is the still-forming bar, so
    only earlier ones are emitted. ``last_update`` is the time of the last
    market data tick (``reqMktData``), which drives the stale-feed breaker.
    """

    def __init__(self, adapter: IBGatewayAdapter, symbol: str, bar_minutes: int = 5,
                 use_rth: bool = False, duration: str = "3 D") -> None:
        from datetime import timedelta
        self.a, self.symbol = adapter, symbol
        self.size = timedelta(minutes=bar_minutes)
        self.use_rth, self.duration = use_rth, duration
        self._bars = None
        self._ticker = None
        self._emitted: Optional[datetime] = None

    def _start(self) -> None:
        if self._bars is None:
            ib, c = self.a.ib, self.a.contract(self.symbol)
            size = f"{int(self.size.total_seconds() // 60)} min" + ("s" if self.size.total_seconds() > 60 else "")
            self._bars = ib.reqHistoricalData(c, endDateTime="", durationStr=self.duration,
                                              barSizeSetting=size, whatToShow="TRADES",
                                              useRTH=self.use_rth, formatDate=2, keepUpToDate=True)
            self._ticker = ib.reqMktData(c)

    def _to_bar(self, b) -> Bar:
        start = b.date if isinstance(b.date, datetime) else datetime.fromisoformat(str(b.date))
        if start.tzinfo is None:
            start = start.replace(tzinfo=timezone.utc)
        return Bar(ts=start + self.size, open=b.open, high=b.high, low=b.low, close=b.close,
                   volume=float(b.volume or 0), symbol=self.symbol)

    @property
    def last_update(self) -> Optional[datetime]:
        t = getattr(self._ticker, "time", None)
        return t if t is None or t.tzinfo else t.replace(tzinfo=timezone.utc)

    def now(self) -> datetime:
        return datetime.now(timezone.utc)

    @property
    def finished(self) -> bool:
        return False

    def warmup(self):
        self._start()
        done = [self._to_bar(b) for b in list(self._bars)[:-1]]
        if done:
            self._emitted = done[-1].ts
        return done

    def next_bar(self):
        self._start()
        self.a.ib.sleep(0)   # let ib_async process incoming messages
        for b in list(self._bars)[:-1]:
            bar = self._to_bar(b)
            if self._emitted is None or bar.ts > self._emitted:
                self._emitted = bar.ts
                return bar
        return None
