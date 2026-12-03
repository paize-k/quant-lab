"""OANDA v20 REST adapter and candle feed (stdlib only, no extra packages).

Credentials come from environment variables, never from code:

    OANDA_API_TOKEN   personal access token (OANDA hub > Manage API Access)
    OANDA_ACCOUNT_ID  e.g. 101-004-1234567-001

Put them in a git-ignored ``.env`` file (copy ``.env.example``); it is read
automatically when the client starts. See ``quant_lab.core.env``.

``live=False`` (the default) talks to the **practice** server
``api-fxpractice.oanda.com``. The live server needs ``live=True`` *and* the
run script's explicit ``--live`` flag.

How a bracket maps to OANDA
---------------------------
OANDA attaches protection to a *trade*: an order with ``stopLossOnFill`` and
``takeProfitOnFill`` creates a trade whose SL and TP rest on OANDA's
servers. Each leg is sent as its own order, so each leg is its own trade
with its own SL/TP pair (OANDA cancels the sibling when one fills, which is
OCA). Orders and trades carry ``clientExtensions.id = <client_id>:L<leg>``
so everything maps back after a restart.

Fills come from the account's transaction stream
(``/transactions/sinceid``). ``ORDER_FILL`` transactions tell us whether a
trade was opened (entry) or closed, and why (``STOP_LOSS_ORDER``,
``TAKE_PROFIT_ORDER``, ``MARKET_ORDER_TRADE_CLOSE``). The realised P&L in
account currency is taken from OANDA directly.

Tested against recorded-shape fake responses, not yet against the live
practice API. Run it on practice first and compare with the OANDA web app.
"""

from __future__ import annotations

import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

import pandas as pd

from quant_lab.core.data import bars_from_dataframe
from quant_lab.core.env import load_env
from quant_lab.core.live.broker import (
    BrokerAdapter, BrokerAuthError, BrokerConnectionError, BrokerError,
)
from quant_lab.core.live.feed import DataFeed
from quant_lab.core.live.types import (
    AccountSnapshot, BracketRequest, BrokerPosition, Fill, FillKind, merge_entry_fills,
)
from quant_lab.core.types import Bar, OrderType
from quant_lab.forex.config.pairs import get_pair
from quant_lab.forex.data.oanda import GRANULARITY, candles_from_oanda

PRACTICE = "https://api-fxpractice.oanda.com"
LIVE = "https://api-fxtrade.oanda.com"

# transport(method, url, headers, body) -> (status, parsed json)
Transport = Callable[[str, str, Mapping[str, str], Optional[bytes]], Tuple[int, Any]]

REASON_KIND = {
    "STOP_LOSS_ORDER": FillKind.STOP, "GUARANTEED_STOP_LOSS_ORDER": FillKind.STOP,
    "TRAILING_STOP_LOSS_ORDER": FillKind.STOP, "TAKE_PROFIT_ORDER": FillKind.TARGET,
}


def _urllib_transport(timeout: float) -> Transport:
    """Real HTTP transport. Network failures come out as
    ``BrokerConnectionError``; ``sent`` says whether the request may have
    reached OANDA (needed to decide if an order is safe to send again)."""
    def send(method, url, headers, body):
        req = urllib.request.Request(url, data=body, method=method, headers=dict(headers))
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
            try:
                return r.status, json.loads(raw or b"{}")
            except ValueError as e:     # cut-off body: the request did reach OANDA
                raise BrokerConnectionError(f"unreadable reply from OANDA: {e}", sent=True) from e
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read() or b"{}")
            except (ValueError, OSError):
                return e.code, {"errorMessage": str(e)}
        except urllib.error.URLError as e:
            # Raised while connecting (DNS, refused, reset or timed-out TLS
            # handshake): nothing reached OANDA yet.
            raise BrokerConnectionError(f"network: {e.reason}", sent=False) from e
        except (OSError, http.client.HTTPException) as e:
            # Raised while waiting for / reading the reply (reset, timeout,
            # remote closed): OANDA may have acted on the request.
            raise BrokerConnectionError(f"network: {e!r}", sent=True) from e
    return send


def _print_retry(info: Mapping[str, Any]) -> None:
    """Default retry notice: one JSON line on stderr, which the dashboard log shows."""
    print(json.dumps({"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                      "level": "WARNING", "event": "network_retry", **info}), file=sys.stderr, flush=True)


class OandaClient:
    """Thin v20 REST client with retries for network trouble.

    A failed request is tried again up to ``retries`` times in total, waiting
    ``backoff``, ``2*backoff``, ``4*backoff``... seconds in between, when it
    failed *transiently*:

    * the connection failed before the request went out (reset, TLS
      handshake timeout, DNS): safe to resend for every method;
    * the connection broke after it went out, or OANDA answered 5xx/429:
      resent only for ``GET``, which changes nothing. An order or a close is
      not resent blind; the bot finds out what happened on its next poll.

    401/403 raise ``BrokerAuthError`` at once; other 4xx raise ``BrokerError``.
    When retries run out the caller gets ``BrokerConnectionError``.
    """

    default_sleep = staticmethod(time.sleep)   # tests swap this out

    def __init__(self, token: Optional[str] = None, account_id: Optional[str] = None, live: bool = False,
                 transport: Optional[Transport] = None, timeout: float = 10.0, retries: int = 3,
                 backoff: float = 2.0, sleep: Optional[Callable[[float], None]] = None,
                 on_retry: Optional[Callable[[Mapping[str, Any]], None]] = _print_retry) -> None:
        if not (token and account_id):
            load_env()
        self.token = token or os.environ.get("OANDA_API_TOKEN", "")
        self.account_id = account_id or os.environ.get("OANDA_ACCOUNT_ID", "")
        if not self.token or not self.account_id:
            raise BrokerError("set OANDA_API_TOKEN and OANDA_ACCOUNT_ID (in .env, see .env.example)")
        self.base = LIVE if live else PRACTICE
        self.send = transport or _urllib_transport(timeout)
        self.retries, self.backoff, self.on_retry = max(1, retries), backoff, on_retry
        self.sleep = sleep or self.default_sleep

    def request(self, method: str, path: str, params: Optional[Mapping[str, Any]] = None,
                body: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        url = self.base + path.replace("{acct}", self.account_id)
        if params:
            url += "?" + urllib.parse.urlencode(params)
        headers = {"Authorization": f"Bearer {self.token}", "Content-Type": "application/json",
                   "Accept-Datetime-Format": "RFC3339"}
        payload = json.dumps(body).encode() if body else None
        safe_to_resend = method.upper() == "GET"
        attempt = 0
        while True:
            attempt += 1
            try:
                status, data = self.send(method, url, headers, payload)
            except BrokerConnectionError as e:
                err, retry = e, safe_to_resend or not e.sent
            else:
                if status < 400:
                    return data
                msg = f"OANDA {status}: {data.get('errorMessage', data) if isinstance(data, dict) else data}"
                if status in (401, 403):
                    raise BrokerAuthError(msg + " (check OANDA_API_TOKEN and the account id in .env)")
                if status < 500 and status != 429:
                    raise BrokerError(msg)
                err, retry = BrokerConnectionError(msg, sent=True), safe_to_resend
            if not retry or attempt >= self.retries:
                raise err
            wait = self.backoff * 2 ** (attempt - 1)
            if self.on_retry:
                self.on_retry({"method": method, "path": path.split("?")[0], "attempt": attempt,
                               "of": self.retries, "wait_s": wait, "error": str(err)})
            self.sleep(wait)


def _ts(s: str) -> datetime:
    # RFC3339 with nanoseconds: trim to microseconds for fromisoformat
    s = s.replace("Z", "+00:00")
    if "." in s:
        head, rest = s.split(".", 1)
        frac, tz = rest[:-6], rest[-6:]
        s = f"{head}.{frac[:6]}{tz}"
    return datetime.fromisoformat(s)


def _leg_id(cid: str, leg: int) -> str:
    return f"{cid}:L{leg}"


def _split(ext_id: str) -> Optional[Tuple[str, int]]:
    try:
        cid, leg = ext_id.rsplit(":L", 1)
        return cid, int(leg)
    except (ValueError, AttributeError):
        return None


class OandaAdapter(BrokerAdapter):
    name = "oanda"

    def __init__(self, client: OandaClient, last_transaction_id: Optional[str] = None,
                 on_cursor: Optional[Callable[[str], None]] = None, max_drift: float = 0.5) -> None:
        self.c = client
        self.max_drift = max_drift
        self.cursor = last_transaction_id
        self.on_cursor = on_cursor
        self._trade_leg: Dict[str, Tuple[str, int]] = {}

    def connect(self) -> None:
        if self.cursor is None:   # first ever run: start from "now"
            self._set_cursor(self.c.request("GET", "/v3/accounts/{acct}/summary")["lastTransactionID"])
        for t in self._open_trades():
            self._remember(t)

    def _set_cursor(self, txn_id: str) -> None:
        self.cursor = str(txn_id)
        if self.on_cursor:
            self.on_cursor(self.cursor)

    def _fmt(self, symbol: str, price: float) -> str:
        return f"{price:.{get_pair(symbol, profile=None).price_precision}f}"

    # ---------------------------------------------------------- queries
    def account(self) -> AccountSnapshot:
        a = self.c.request("GET", "/v3/accounts/{acct}/summary")["account"]
        return AccountSnapshot(float(a["balance"]), float(a["NAV"]), a.get("currency", "USD"))

    def positions(self) -> List[BrokerPosition]:
        out = []
        for p in self.c.request("GET", "/v3/accounts/{acct}/openPositions").get("positions", []):
            lu, su = float(p["long"]["units"]), float(p["short"]["units"])
            q = lu + su   # short units are negative
            if q:
                px = float((p["long"] if lu else p["short"]).get("averagePrice", 0))
                out.append(BrokerPosition(p["instrument"], q, px))
        return out

    def _open_trades(self) -> List[Dict[str, Any]]:
        return self.c.request("GET", "/v3/accounts/{acct}/openTrades").get("trades", [])

    def _pending(self) -> List[Dict[str, Any]]:
        return [o for o in self.c.request("GET", "/v3/accounts/{acct}/pendingOrders").get("orders", [])
                if o.get("type") in ("MARKET_IF_TOUCHED", "STOP", "LIMIT")]

    def _remember(self, trade: Mapping[str, Any]) -> None:
        p = _split(trade.get("clientExtensions", {}).get("id", ""))
        if p:
            self._trade_leg[str(trade["id"])] = p

    def working_brackets(self) -> List[str]:
        ids = set()
        for t in self._open_trades():
            p = _split(t.get("clientExtensions", {}).get("id", ""))
            if p:
                ids.add(p[0])
        for o in self._pending():
            p = _split(o.get("clientExtensions", {}).get("id", ""))
            if p:
                ids.add(p[0])
        return sorted(ids)

    # ------------------------------------------------------------ orders
    def live_quote(self, symbol: str) -> Tuple[float, float]:
        """Current (bid, ask) from OANDA's pricing endpoint."""
        p = self.c.request("GET", "/v3/accounts/{acct}/pricing", params={"instruments": symbol})
        prices = p.get("prices", [])
        if not prices or not prices[0].get("tradeable", False):
            raise BrokerError(f"{symbol} is not tradeable right now")
        return float(prices[0]["bids"][0]["price"]), float(prices[0]["asks"][0]["price"])

    def _pre_trade_check(self, req: BracketRequest) -> Optional[float]:
        """Check the bracket against the live price *before* sending it, and
        return the stop distance for a market entry.

        OANDA rejects a stop that is already through the fill price
        (STOP_LOSS_ON_FILL_LOSS). That happens when the bot decided on a price
        that isn't the market's: an old bar, a replayed file, synthetic data.
        So: if the live price has drifted more than ``max_drift`` of the stop
        distance from the price the bot sized from, refuse with a clear error.
        Otherwise send the stop as a *distance*, which OANDA applies to the
        actual fill, so slippage can never put it on the wrong side."""
        bid, ask = self.live_quote(req.symbol)
        live = ask if req.side > 0 else bid
        ref = req.ref_price if req.ref_price is not None else live
        dist = abs(ref - req.stop)
        if dist <= 0:
            raise BrokerError("stop distance is zero")
        if abs(live - ref) > self.max_drift * dist:
            raise BrokerError(
                f"price check failed for {req.symbol}: the bot sized from {ref:.5f} but the live "
                f"{'ask' if req.side > 0 else 'bid'} is {live:.5f} (stop distance {dist:.5f}). "
                "The signal came from prices that are not the live market: is the bot on live candles?")
        for leg in req.legs:
            if leg.target is not None and (leg.target - live) * req.side <= 0:
                raise BrokerError(f"target {leg.target:.5f} is already through the live price {live:.5f}")
        return dist if req.order_type is OrderType.MARKET else None

    def place_bracket(self, req: BracketRequest) -> None:
        if req.client_id in self.working_brackets():
            return   # idempotent
        stop_distance = self._pre_trade_check(req)
        for i, leg in enumerate(req.legs):
            ext = {"id": _leg_id(req.client_id, i), "tag": "quant_lab", "comment": req.tag[:100]}
            order: Dict[str, Any] = {
                "instrument": req.symbol, "units": str(int(round(req.side * leg.qty))),
                "positionFill": "DEFAULT", "clientExtensions": ext, "tradeClientExtensions": ext,
                "stopLossOnFill": (
                    {"distance": self._fmt(req.symbol, stop_distance), "timeInForce": "GTC"}
                    if stop_distance is not None else
                    {"price": self._fmt(req.symbol, req.stop), "timeInForce": "GTC"}),
            }
            if leg.target is not None:
                order["takeProfitOnFill"] = {"price": self._fmt(req.symbol, leg.target), "timeInForce": "GTC"}
            if req.order_type is OrderType.MARKET:
                order.update(type="MARKET", timeInForce="FOK")
            else:
                order.update(type="STOP" if req.order_type is OrderType.STOP else "LIMIT",
                             price=self._fmt(req.symbol, req.entry_price), timeInForce="GTC")
            try:
                resp = self.c.request("POST", "/v3/accounts/{acct}/orders", body={"order": order})
            except BrokerError as e:
                if "CLIENT_ORDER_ID_ALREADY_EXISTS" in str(e):
                    continue
                raise
            if "orderCancelTransaction" in resp:
                raise BrokerError(f"OANDA cancelled leg {i}: {resp['orderCancelTransaction'].get('reason')}")
            opened = resp.get("orderFillTransaction", {}).get("tradeOpened")
            if opened:
                self._trade_leg[str(opened["tradeID"])] = (req.client_id, i)

    def _my_trades(self, cid: str) -> List[Dict[str, Any]]:
        return [t for t in self._open_trades()
                if (_split(t.get("clientExtensions", {}).get("id", "")) or ("",))[0] == cid]

    def modify_stop(self, client_id: str, new_stop: float) -> None:
        trades = self._my_trades(client_id)
        if not trades:
            raise BrokerError(f"no open trades for {client_id}")
        for t in trades:
            self.c.request("PUT", f"/v3/accounts/{{acct}}/trades/{t['id']}/orders",
                           body={"stopLoss": {"price": self._fmt(t["instrument"], new_stop), "timeInForce": "GTC"}})

    def cancel_bracket(self, client_id: str) -> None:
        for o in self._pending():
            p = _split(o.get("clientExtensions", {}).get("id", ""))
            if p and p[0] == client_id:
                self.c.request("PUT", f"/v3/accounts/{{acct}}/orders/{o['id']}/cancel")

    def close_bracket(self, client_id: str) -> None:
        self.cancel_bracket(client_id)
        for t in self._my_trades(client_id):
            self.c.request("PUT", f"/v3/accounts/{{acct}}/trades/{t['id']}/close", body={"units": "ALL"})

    # ------------------------------------------------------------- fills
    def _leg_of_trade(self, trade_id: str) -> Optional[Tuple[str, int]]:
        if trade_id not in self._trade_leg:
            try:   # a trade we never saw open (opened and closed while we were down)
                t = self.c.request("GET", f"/v3/accounts/{{acct}}/trades/{trade_id}")["trade"]
                self._remember(t)
            except (BrokerError, KeyError):
                return None
        return self._trade_leg.get(trade_id)

    def poll_fills(self) -> List[Fill]:
        if self.cursor is None:
            self.connect()
        data = self.c.request("GET", "/v3/accounts/{acct}/transactions/sinceid", params={"id": self.cursor})
        out: List[Fill] = []
        for tx in data.get("transactions", []):
            if tx.get("type") != "ORDER_FILL":
                continue
            ts, fee = _ts(tx["time"]), abs(float(tx.get("commission", 0) or 0))
            opened = tx.get("tradeOpened")
            if opened:
                ext = opened.get("clientExtensions", {}).get("id") or tx.get("clientOrderID", "")
                p = _split(ext)
                if p:
                    self._trade_leg[str(opened["tradeID"])] = p
                    u = float(opened["units"])
                    out.append(Fill(p[0], None, FillKind.ENTRY, 1 if u > 0 else -1, abs(u),
                                    float(opened["price"]), ts, fee, str(tx["id"])))
            kind = REASON_KIND.get(tx.get("reason", ""), FillKind.CLOSE)
            for closed in tx.get("tradesClosed", []) + ([tx["tradeReduced"]] if tx.get("tradeReduced") else []):
                p = self._leg_of_trade(str(closed["tradeID"]))
                if not p:
                    continue   # not ours
                u = float(closed["units"])
                out.append(Fill(p[0], p[1], kind, 1 if u > 0 else -1, abs(u), float(closed["price"]), ts,
                                0.0 if opened else fee, str(tx["id"]),
                                realized_pnl=float(closed.get("realizedPL", 0)) + float(closed.get("financing", 0))))
        if data.get("lastTransactionID"):
            self._set_cursor(data["lastTransactionID"])
        return merge_entry_fills(out)


class OandaCandleFeed(DataFeed):
    """Polls OANDA for completed bid/ask candles.

    Every ``next_bar`` call fetches the latest price (the heartbeat that
    feeds the 2-second stale-feed breaker). A candle request is only made
    once the current bar should have closed. ``last_update`` is the time of
    the last successful *tradeable* price, so a market that is closed or an
    API that stops answering both read as stale.
    """

    def __init__(self, client: OandaClient, instrument: str, granularity: str = "M15",
                 warmup_count: int = 500, clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)) -> None:
        if granularity not in GRANULARITY:
            raise ValueError(f"unknown granularity {granularity}")
        self.c, self.instrument, self.gran = client, instrument, granularity
        self.step = pd.Timedelta(GRANULARITY[granularity]).to_pytimedelta()
        self.warmup_count, self.clock = warmup_count, clock
        self.last_bar_ts: Optional[datetime] = None
        self.last_update = None
        self.last_error: Optional[str] = None   # read by the bot, which logs changes

    def now(self) -> datetime:
        return self.clock()

    def _bars(self, count: int) -> List[Bar]:
        data = self.c.request("GET", f"/v3/instruments/{self.instrument}/candles",
                              params={"price": "BA", "granularity": self.gran, "count": count})
        df = candles_from_oanda(data)
        return [] if df.empty else list(bars_from_dataframe(df, symbol=self.instrument, tz="UTC"))

    @property
    def next_due(self) -> Optional[datetime]:
        """When the next candle should close."""
        return None if self.last_bar_ts is None else self.last_bar_ts + self.step

    def warmup(self) -> List[Bar]:
        bars = self._bars(self.warmup_count)
        if bars:
            self.last_bar_ts = bars[-1].ts
        return bars

    def heartbeat(self) -> None:
        try:
            p = self.c.request("GET", "/v3/accounts/{acct}/pricing", params={"instruments": self.instrument})
            prices = p.get("prices", [])
            if prices and prices[0].get("tradeable", False):
                self.last_update = self.clock()
                self.last_error = None
            else:
                self.last_error = f"{self.instrument} not tradeable (market closed?)"
        except BrokerAuthError:
            raise                               # bad token: stop loudly, retrying won't help
        except BrokerError as e:
            self.last_error = f"pricing: {e}"   # stays stale; the breaker blocks entries

    def next_bar(self) -> Optional[Bar]:
        self.heartbeat()
        now = self.clock()
        if self.last_bar_ts is not None and now < self.last_bar_ts + self.step:
            return None
        try:
            new = [b for b in self._bars(3) if self.last_bar_ts is None or b.ts > self.last_bar_ts]
        except BrokerAuthError:
            raise
        except BrokerError as e:
            self.last_error = f"candles: {e}"
            return None
        if not new:
            return None
        self.last_bar_ts = new[0].ts
        return new[0]
