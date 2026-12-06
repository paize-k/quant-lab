"""Telegram trade alerts, so a person can copy the bot's trades by hand.

The bot already reports every event (``bracket_sent``, ``fill``,
``trade_closed``...) through ``Reporter``. ``TelegramNotifier`` listens to
those events, turns the ones a copy trader needs into short plain-text
messages and sends them to one Telegram chat:

* **new trade**: pair, direction, order type, entry, stop (and its distance
  in pips), target, size, and the risk as % of the balance;
* **filled**, **stop moved**, **stop to breakeven**, **entry expired**;
* **closed**: exit price, reason, P&L and the result in R;
* **bot problems**: halted, crashed, daily-loss breaker, network down;
* optionally **blocked signals** (``TELEGRAM_BLOCKED=1``).

Two rules matter more than the messages themselves:

1. **Sending never slows or stops the bot.** ``notify`` only formats the
   text and puts it on a queue; a background thread does the network call,
   with a few retries. If Telegram is down the message is dropped and
   counted, and the bot carries on trading.
2. **The token never appears in a log.** It is part of the Telegram URL, so
   every error text is scrubbed before it is printed.

Settings come from ``.env`` (see ``.env.example``)::

    TELEGRAM_BOT_TOKEN=123456:ABC...   # from @BotFather
    TELEGRAM_CHAT_ID=987654321         # your chat with the bot
    TELEGRAM_BLOCKED=0                 # 1 = also send blocked signals
    TELEGRAM_COPY_BALANCE=             # e.g. 10000: also show the size for
                                       # an account of this balance

With a ``PropDesk`` (``prop=``, set up from the ``PROP_*`` settings, see
``prop.py``) every trade alert also carries the lot size for a prop account,
its news-window and Friday warnings, and the room left under its limits.
"""

from __future__ import annotations

import json
import os
import queue
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Mapping, Optional, Tuple

API = "https://api.telegram.org"

# post(url, body) -> (http status, parsed JSON reply). Injectable for tests.
Post = Callable[[str, bytes], Tuple[int, Dict[str, Any]]]

_TRUE = {"1", "true", "yes", "on"}


class TelegramNotifier:
    def __init__(self, token: str, chat_id: str, *, label: str = "", send_blocked: bool = False,
                 copy_balance: Optional[float] = None, timeout: float = 5.0, attempts: int = 3,
                 min_interval: float = 1.0, max_queue: int = 200, post: Optional[Post] = None,
                 threaded: bool = True, sleep: Callable[[float], None] = time.sleep,
                 err=None, prop=None) -> None:
        if not token or not chat_id:
            raise ValueError("TelegramNotifier needs a bot token and a chat id")
        self._token, self.chat_id = token, str(chat_id)
        self.label, self.send_blocked, self.copy_balance = label, send_blocked, copy_balance
        self.prop = prop                     # optional PropDesk (prop-account sizing and limits)
        self.timeout, self.attempts, self.min_interval = timeout, max(1, attempts), min_interval
        self._post = post or self._http_post
        self._sleep = sleep
        self._err = err if err is not None else sys.stderr
        self.sent = self.failed = self.dropped = 0
        self._last_stop: Dict[str, float] = {}
        self._net_down: Dict[str, bool] = {}
        self._last_send = 0.0
        self._q: "queue.Queue[Optional[str]]" = queue.Queue(maxsize=max_queue)
        self._thread: Optional[threading.Thread] = None
        if threaded:
            self._thread = threading.Thread(target=self._worker, name="telegram-alerts", daemon=True)
            self._thread.start()

    # ------------------------------------------------------------ set-up
    @classmethod
    def from_env(cls, env: Optional[Mapping[str, str]] = None, **kw: Any) -> Optional["TelegramNotifier"]:
        """A notifier if both TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID are set, else ``None``."""
        env = os.environ if env is None else env
        token = (env.get("TELEGRAM_BOT_TOKEN") or "").strip()
        chat = (env.get("TELEGRAM_CHAT_ID") or "").strip()
        if not token or not chat:
            return None
        kw.setdefault("send_blocked", (env.get("TELEGRAM_BLOCKED") or "").strip().lower() in _TRUE)
        bal = (env.get("TELEGRAM_COPY_BALANCE") or "").strip().replace(",", "")
        if bal and "copy_balance" not in kw:
            try:
                kw["copy_balance"] = float(bal) if float(bal) > 0 else None
            except ValueError:
                pass
        return cls(token, chat, **kw)

    def scrub(self, text: str) -> str:
        """Remove the token from any text (error messages can contain the URL)."""
        return str(text).replace(self._token, "***")

    # ------------------------------------------------------------ public
    def notify(self, bot: str, event: str, level: str = "info", fields: Optional[Mapping[str, Any]] = None) -> None:
        """Called for every bot event. Never raises, never blocks."""
        try:
            text = self.format(bot, event, level, dict(fields or {}))
            if text:
                self.send(text)
        except Exception as e:  # noqa: BLE001 - alerts must never take the bot down
            self._warn(f"telegram: could not format {event}: {e!r}")

    def send(self, text: str) -> None:
        """Queue one message (sent in the background)."""
        if self._thread is None:            # synchronous mode (tests, the setup script)
            self._deliver(text)
            return
        try:
            self._q.put_nowait(text)
        except queue.Full:
            self.dropped += 1

    def send_now(self, text: str) -> Tuple[bool, str]:
        """Send one message right away and say what happened (setup/test script)."""
        try:
            status, reply = self._post(self._url("sendMessage"), self._body(text))
        except Exception as e:  # noqa: BLE001
            return False, self.scrub(repr(e))
        if status == 200 and reply.get("ok"):
            return True, "sent"
        return False, self.scrub(f"HTTP {status}: {reply.get('description', reply)}")

    def close(self, timeout: float = 5.0) -> None:
        """Give queued messages up to ``timeout`` seconds to go out."""
        if self._thread is None or not self._thread.is_alive():
            return
        try:
            self._q.put(None, timeout=timeout)
        except queue.Full:
            return
        self._thread.join(timeout)

    # ------------------------------------------------------------ format
    def format(self, bot: str, event: str, level: str, f: Dict[str, Any]) -> Optional[str]:
        head = f"[{self.label}] " if self.label else ""
        sym = f.get("symbol") or bot
        if event == "bracket_sent":
            return head + _join(self._new_trade(sym, f), self._prop("on_new_trade", bot, f))
        if event == "fill" and f.get("kind") == "entry":
            return head + _join(f"FILLED {_dir(f.get('side'))} {sym} at {_px(f.get('price'))} "
                                f"({_qty(f.get('qty'))} units)", self._prop("on_fill", f))
        if event == "stop_modified" or event == "stop_to_breakeven":
            stop = f.get("stop")
            self._prop("on_stop", bot, stop)
            if stop is None or self._last_stop.get(bot) == stop:
                return None
            self._last_stop[bot] = stop
            what = "MOVE STOP TO BREAKEVEN" if event == "stop_to_breakeven" else "MOVE STOP"
            return head + f"{what} {sym}: new stop {_px(stop)}"
        if event == "trade_closed":
            self._last_stop.pop(bot, None)
            return head + _join(self._closed(sym, f), self._prop("on_closed", f))
        if event == "entry_expired":
            self._prop("on_expired", f)
            return head + (f"ENTRY EXPIRED {sym}: the order did not fill and was cancelled. "
                           f"Cancel yours too if it is still working.")
        if event in ("entry_blocked", "macro_block"):
            if not self.send_blocked:
                return None
            side = f" {_dir(f.get('side'))}" if f.get("side") else ""
            why = f.get("reason") or "blocked"
            if f.get("filter") and not str(why).startswith(f["filter"]):
                why = f"{f['filter']} filter: {why}"
            return head + f"BLOCKED{side} {sym}: {why} (no trade taken)"
        if event == "breaker":
            return head + (f"RISK LOCK {sym}: {f.get('reason')}. No new entries until it resets; "
                           f"open trades keep their stops.")
        if event == "halted":
            return head + (f"BOT HALTED {sym}: {f.get('reason')}. Open trades keep their stops; "
                           f"check your copies by hand.")
        if event == "crash":
            return head + f"BOT CRASHED {sym}: {f.get('error')}. Open trades keep their stops."
        if event == "network_error":
            if self._net_down.get(bot):
                return None
            self._net_down[bot] = True
            return head + f"NETWORK DOWN {sym}: the bot is retrying. Open trades keep their stops."
        if event == "network_ok":
            if not self._net_down.pop(bot, False):
                return None
            return head + f"NETWORK BACK {sym}: the bot is trading again."
        return None

    def _prop(self, method: str, *args: Any) -> List[str]:
        """Prop-desk lines for an event; a prop-desk failure never loses the alert."""
        if self.prop is None:
            return []
        try:
            return getattr(self.prop, method)(*args) or []
        except Exception as e:  # noqa: BLE001
            self._warn(f"prop desk: {method} failed: {e!r}")
            return ["(prop-account lines unavailable: see the bot's log)"]

    def _new_trade(self, sym: str, f: Dict[str, Any]) -> str:
        side, qty, entry, stop = f.get("side"), f.get("qty"), f.get("entry"), f.get("stop")
        otype = (f.get("order_type") or "market").upper()
        pip = f.get("pip_size")
        lines = [f"NEW TRADE: {_dir(side)} {sym}"]
        if otype == "MARKET":
            lines.append(f"Entry: market, about {_px(entry)}")
        else:
            lines.append(f"Entry: {otype} order at {_px(entry)} (cancelled if not filled next bar)")
        dist = abs(entry - stop) if entry is not None and stop is not None else None
        unit = "points" if _is_index(sym) else "pips"
        lines.append(f"Stop: {_px(stop)}" + (f" ({dist / pip:.1f} {unit})" if dist and pip else ""))
        targets = [t for _, t in (f.get("legs") or []) if t is not None]
        if not targets:
            lines.append("Target: none (the bot exits on its signal or trailing stop)")
        else:
            for i, t in enumerate(targets, 1):
                rr = abs(t - entry) / dist if dist else None
                name = "Target" if len(targets) == 1 else f"Target {i}"
                lines.append(f"{name}: {_px(t)}" + (f" ({rr:.1f}R)" if rr else ""))
        lots = f" ({qty / 100_000:.2f} lots)" if qty and "_" in sym and not _is_index(sym) else ""
        lines.append(f"Size: {_qty(qty)} units{lots}")
        pct, money, bal = f.get("risk_pct"), f.get("risk_money"), f.get("balance")
        if pct is not None:
            lines.append(f"Risk: {pct:.2f}% of balance ({money:,.2f} of {bal:,.2f})")
        if self.copy_balance and qty and bal:
            mine = qty * self.copy_balance / bal
            lots_c = f" ({mine / 100_000:.2f} lots)" if "_" in sym and not _is_index(sym) else ""
            lines.append(f"Your size at {self.copy_balance:,.0f}: {_qty(mine)} units{lots_c}")
        if f.get("tag"):
            lines.append(f"Reason: {f['tag']}")
        return "\n".join(lines)

    @staticmethod
    def _closed(sym: str, f: Dict[str, Any]) -> str:
        net, risk = f.get("net_pnl"), f.get("risk_money")
        r = f" ({net / risk:+.2f}R)" if net is not None and risk else ""
        lines = [f"CLOSED: {_dir(f.get('side'))} {sym}"]
        if f.get("entry_price") is not None:
            lines.append(f"Entry {_px(f.get('entry_price'))} -> exit {_px(f.get('exit_price'))}")
        lines.append(f"Reason: {f.get('reason')}")
        if net is not None:
            lines.append(f"P&L: {net:+,.2f}{r}")
        return "\n".join(lines)

    # ------------------------------------------------------------ sending
    def _url(self, method: str) -> str:
        return f"{API}/bot{self._token}/{method}"

    def _body(self, text: str) -> bytes:
        return json.dumps({"chat_id": self.chat_id, "text": text[:4000],
                           "disable_web_page_preview": True}).encode()

    def _http_post(self, url: str, body: bytes) -> Tuple[int, Dict[str, Any]]:
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:      # 400/401/403/429 come back with a JSON body
            try:
                return e.code, json.loads(e.read() or b"{}")
            except ValueError:
                return e.code, {}

    def _worker(self) -> None:
        while True:
            text = self._q.get()
            if text is None:
                return
            self._deliver(text)

    def _deliver(self, text: str) -> bool:
        wait = self.min_interval - (time.monotonic() - self._last_send)
        if wait > 0 and self._thread is not None:
            self._sleep(wait)                      # Telegram allows about 1 message/second per chat
        why = ""
        for attempt in range(self.attempts):
            try:
                status, reply = self._post(self._url("sendMessage"), self._body(text))
            except Exception as e:  # noqa: BLE001 - network errors: retry, then give up quietly
                status, reply, why = 0, {}, repr(e)
            else:
                if status == 200 and reply.get("ok"):
                    self.sent += 1
                    self._last_send = time.monotonic()
                    return True
                why = f"HTTP {status}: {reply.get('description', '')}"
                if status in (400, 401, 403, 404):  # bad token or chat id: retrying won't help
                    break
            if attempt + 1 < self.attempts:
                retry_after = (reply.get("parameters") or {}).get("retry_after")
                self._sleep(float(retry_after) if retry_after else 2.0 ** attempt)
        self.failed += 1
        self._last_send = time.monotonic()
        self._warn(f"telegram: message not sent ({why})")
        return False

    def _warn(self, msg: str) -> None:
        try:
            print(self.scrub(msg), file=self._err)
        except Exception:  # noqa: BLE001
            pass


def _join(text: str, extra: List[str]) -> str:
    return "\n".join([text, *extra]) if extra else text


def _dir(side: Any) -> str:
    if isinstance(side, str) and side.lower() in ("long", "buy", "short", "sell"):
        return "BUY" if side.lower() in ("long", "buy") else "SELL"
    try:
        return "BUY" if int(side) > 0 else "SELL"
    except (TypeError, ValueError):
        return "?"


def _px(x: Any) -> str:
    if x is None:
        return "?"
    return f"{x:.5f}".rstrip("0").rstrip(".") if abs(x) < 1000 else f"{x:,.2f}"


def _is_index(sym: str) -> bool:
    """Index CFDs (NAS100_USD, DE30_EUR) have digits in their name; FX pairs don't."""
    return any(ch.isdigit() for ch in sym or "")


def _qty(x: Any) -> str:
    return "?" if x is None else f"{x:,.0f}"


def find_chat_ids(token: str, post: Optional[Post] = None, timeout: float = 10.0):
    """Chats that recently messaged the bot, as ``([(chat_id, name), ...], error)``.

    Telegram keeps a bot's unread updates for 24 hours, so press Start in
    the bot's chat shortly before running this.
    """
    def _get(url: str, body: bytes) -> Tuple[int, Dict[str, Any]]:
        req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read() or b"{}")
        except urllib.error.HTTPError as e:
            try:
                return e.code, json.loads(e.read() or b"{}")
            except ValueError:
                return e.code, {}
    post = post or _get
    try:
        status, reply = post(f"{API}/bot{token}/getUpdates", b"{}")
    except Exception as e:  # noqa: BLE001
        return [], repr(e).replace(token, "***")
    if status != 200 or not reply.get("ok"):
        hint = " (check TELEGRAM_BOT_TOKEN)" if status in (401, 404) else ""
        return [], f"HTTP {status}: {reply.get('description', '')}{hint}".replace(token, "***")
    seen: Dict[str, str] = {}
    for upd in reply.get("result", []):
        msg = upd.get("message") or upd.get("my_chat_member") or upd.get("channel_post") or {}
        chat = msg.get("chat") or {}
        if "id" in chat:
            name = chat.get("title") or " ".join(x for x in (chat.get("first_name"), chat.get("last_name")) if x)
            seen[str(chat["id"])] = name or chat.get("username") or chat.get("type", "")
    return list(seen.items()), None
