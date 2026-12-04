"""The live trading bot: one instrument, one strategy, any broker.

Each closed bar runs the same steps, in this order:

1. **Fills**: read executions from the broker, update SQLite and the state
   machine. A filled scale-out leg moves the remaining stop to breakeven.
2. **Housekeeping**: cancel an entry that did not fill within
   ``entry_ttl_bars``; roll the trading day; check the daily-loss breaker.
3. **Session**: if the instrument must be flat now (futures: 10 minutes
   before the close), send a market close.
4. **Decide**: give the strategy the closed bar and its position.
5. **Act**: modify the stop, exit, or (if nothing blocks it) size and send a
   new bracket with server-side stop and targets.

The strategy class is the very same object the backtester runs. Only the
plumbing around it changes, which is why paper results can be checked
against the backtest.

Network drops: a ``BrokerConnectionError`` (the broker unreachable after
the adapter's own retries) never kills the loop. If it happens before the
strategy has seen the bar (reading fills or the account), the bar is kept
and tried again a few seconds later; after that point the bar is done and
the next one carries on. Open positions keep their server-side stops the
whole time. Auth errors and real bugs still stop the bot.

Crash safety: a bracket is written to SQLite as ``pending`` *before* it is
sent, and its client id is deterministic, so after a crash ``reconcile``
compares the database with the broker and either resumes or halts for a
human. It never guesses.
"""

from __future__ import annotations

import time as _time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, List, Optional

from quant_lab.core.engine import ScaleOutRule, quote
from quant_lab.core.live.alerts import Reporter
from quant_lab.core.live.breakers import BreakerConfig, CircuitBreakers
from quant_lab.core.live.broker import BrokerAdapter, BrokerConnectionError, BrokerError
from quant_lab.core.live.feed import DataFeed
from quant_lab.core.live.state_machine import BotState, StateMachine
from quant_lab.core.live.store import StateStore
from quant_lab.core.live.types import BracketRequest, Fill, FillKind, Leg, WorkingBracket
from quant_lab.core.strategy import BaseStrategy, StrategyState
from quant_lab.core.types import Bar, Position, Side, Signal, SignalAction

# Seconds to wait before offering a bar again after a network drop (on top
# of the broker adapter's own retries).
NETWORK_RETRY_PAUSE = 5.0

# guard(symbol, side, risk_money, equity) -> reason to block, or None
EntryGuard = Callable[[str, int, float, float], Optional[str]]


@dataclass(frozen=True)
class BotConfig:
    name: str
    symbol: str
    risk_per_trade: float = 0.005
    scale_out: Optional[ScaleOutRule] = None
    breakers: BreakerConfig = BreakerConfig()
    entry_ttl_bars: int = 1          # matches the backtester: an entry lives for one bar
    # Refuse to trade on a bar that closed longer ago than this (None = off).
    # Live feeds set it to about two bar lengths; replays leave it off.
    max_bar_age: Optional[timedelta] = None
    # Log one line per closed bar (live runs), so a quiet bot visibly is alive.
    log_bars: bool = False


class LiveBot:
    def __init__(self, cfg: BotConfig, strategy: BaseStrategy, broker: BrokerAdapter, model: Any,
                 store: StateStore, reporter: Optional[Reporter] = None,
                 guard: Optional[EntryGuard] = None) -> None:
        self.cfg, self.strategy, self.broker, self.model, self.store = cfg, strategy, broker, model, store
        self.report = reporter or Reporter(cfg.name, store)
        self.guard = guard
        self.breakers = CircuitBreakers(cfg.breakers, store, report=self.report)
        self.fsm = StateMachine(BotState(store.get("fsm_state", BotState.STOPPED.value)),
                                on_change=self._on_transition)
        self.state = StrategyState(equity=0.0)
        self.bars_seen = int(store.get("bars_seen", 0))
        self.last_bar: Optional[Bar] = None
        self._stale_bar = False
        self._feed_error: Optional[str] = None
        self._committed: Optional[Bar] = None   # last bar the strategy has seen
        self._net_down = False

    # ================================================================ life
    def _on_transition(self, old: BotState, new: BotState, reason: str) -> None:
        self.store.set(fsm_state=new.value)
        self.report("transition", "warning" if new is BotState.HALTED else "info",
                    old=old.value, new=new.value, reason=reason)

    def start(self, warmup: List[Bar] = ()) -> None:
        if self.fsm.state is not BotState.STOPPED:
            # Last run died without a clean stop: we are recovering from a crash.
            self.report("crash_recovery", "warning", last_state=self.fsm.state.value)
            self.fsm.state = BotState.STOPPED
        self.fsm.transition(BotState.STARTING, "start")
        self.broker.connect()
        self.strategy.reset()
        for bar in warmup:                       # indicators only; signals ignored
            self.state.push(bar, self.strategy.max_history)
            self.strategy.on_bar(bar, self.state)
        self.fsm.transition(BotState.RECONCILING, "start")
        self.reconcile()

    def stop(self, reason: str = "stop requested") -> None:
        """Clean stop. Open positions stay protected by their server-side stop."""
        if self.fsm.state is not BotState.STOPPED:
            self.fsm.transition(BotState.STOPPED, reason)
        self.broker.disconnect()

    def kill_switch(self, reason: str = "kill switch") -> None:
        """Flatten everything this bot holds, cancel all orders, and halt."""
        for b in self.store.open_brackets():
            try:
                self.broker.close_bracket(b["client_id"])
            except BrokerError as e:
                self.report("kill_switch_error", "error", client_id=b["client_id"], error=str(e))
        self.halt(reason)

    def halt(self, reason: str) -> None:
        if self.fsm.state not in (BotState.HALTED, BotState.STOPPED):
            self.fsm.transition(BotState.HALTED, reason)
        self.report("halted", "critical", reason=reason)

    # =========================================================== reconcile
    def reconcile(self) -> None:
        """Make SQLite agree with the broker. The broker is the source of
        truth for what is held; SQLite is the source of truth for *why*."""
        for f in self.broker.poll_fills():       # executions while we were away
            self._apply_fill(f)
        working = set(self.broker.working_brackets())
        mine = self.store.open_brackets()
        for b in mine:
            if b["client_id"] not in working:
                if b["status"] == "pending":
                    # Recorded but never reached the broker (crash before send) or expired.
                    self.store.update_bracket(b["client_id"], status="cancelled")
                    self.report("reconcile_dropped_unsent", "warning", client_id=b["client_id"])
                else:
                    self.store.update_bracket(b["client_id"], status="reconciled_missing")
                    self.report("reconcile_missing_fills", "error", client_id=b["client_id"],
                                note="bracket closed at the broker but its fills were not seen")
        held = sum(p.qty for p in self.broker.positions() if p.symbol == self.cfg.symbol)
        expected = sum(b["side"] * _open_qty(b) for b in self.store.open_brackets() if b["status"] != "pending")
        if abs(held - expected) > 1e-9:
            self.halt(f"position mismatch: broker {held}, database {expected}")
            return
        open_b = self.store.open_brackets()
        if not open_b:
            self.fsm.transition(BotState.FLAT, "reconciled: flat")
        elif any(b["status"] == "closing" for b in open_b):
            self.fsm.transition(BotState.EXITING, "reconciled: close in flight")
        elif any(b["status"] == "open" for b in open_b):
            self.fsm.transition(BotState.IN_POSITION, "reconciled: position open")
        else:
            self.fsm.transition(BotState.ENTRY_PENDING, "reconciled: entry working")
        self.report("reconciled", state=self.fsm.state.value, position=held)

    # ================================================================ loop
    def run(self, feed: DataFeed, poll_seconds: float = 0.25, max_bars: Optional[int] = None,
            sleep: Callable[[float], None] = _time.sleep) -> None:
        """Main loop: checks the feed's heartbeat, then steps on each new bar."""
        self.start(feed.warmup())
        self._announce(feed)
        n = 0
        pending: Optional[Bar] = None
        try:
            while self.fsm.state not in (BotState.HALTED, BotState.STOPPED):
                bar = pending if pending is not None else self.next_bar(feed)
                pending = None
                self.watch_feed(feed)
                if bar is None:
                    if feed.finished:
                        break
                    sleep(poll_seconds)
                    continue
                if not self.try_step(bar, now=feed.now()):
                    pending = bar
                    sleep(max(poll_seconds, NETWORK_RETRY_PAUSE))
                    continue
                n += 1
                if max_bars is not None and n >= max_bars:
                    break
        except KeyboardInterrupt:
            self.stop("stopped by user (Ctrl+C)")
            return
        except Exception as e:  # noqa: BLE001 - log, alert, leave positions protected
            self.report("crash", "critical", error=repr(e))
            raise
        if self.fsm.state is not BotState.HALTED:
            self.stop("feed finished" if feed.finished else "loop ended")

    def next_bar(self, feed: DataFeed) -> Optional[Bar]:
        """``feed.next_bar()``, but a network drop means "no bar yet"."""
        try:
            bar = feed.next_bar()
        except BrokerConnectionError as e:
            self._network_down(e, where="feed")
            return None
        return bar

    def try_step(self, bar: Bar, now: Optional[datetime] = None) -> bool:
        """``step`` that survives a network drop. Returns False when the bar
        should be offered again (the strategy has not seen it yet)."""
        try:
            self.step(bar, now=now)
        except BrokerConnectionError as e:
            retry = self._committed is not bar
            self._network_down(e, where="step", bar_ts=bar.ts.isoformat(), retry_bar=retry)
            return not retry
        if self._net_down:
            self._net_down = False
            self.report("network_ok")
        return True

    def _network_down(self, e: BrokerConnectionError, **info: Any) -> None:
        self._net_down = True
        self.report("network_error", "warning", error=str(e), **info)

    def _announce(self, feed: DataFeed) -> None:
        nxt = getattr(feed, "next_due", None)
        if self.cfg.log_bars and nxt is not None:
            self.report("listening", next_bar_due=nxt.isoformat(), symbol=self.cfg.symbol)

    def watch_feed(self, feed: DataFeed) -> None:
        """Stale-feed breaker, plus a log line when the feed starts or stops
        failing (e.g. OANDA unreachable), so problems are never silent."""
        self.breakers.check_feed(feed.now(), feed.last_update)
        err = getattr(feed, "last_error", None)
        if err != self._feed_error:
            if err:
                self.report("feed_error", "warning", error=err)
            elif self._feed_error:
                self.report("feed_ok")
            self._feed_error = err

    def step(self, bar: Bar, now: Optional[datetime] = None) -> None:
        if self.fsm.state in (BotState.HALTED, BotState.STOPPED, BotState.STARTING, BotState.RECONCILING):
            return
        if self.last_bar is not bar:          # not a retry of a bar a network drop interrupted
            self.last_bar = bar
            self.bars_seen += 1
            self.store.set(bars_seen=self.bars_seen, last_bar_ts=bar.ts.isoformat())

        # 1. fills
        for f in self.broker.poll_fills():
            self._apply_fill(f)
        # 2. housekeeping
        self._expire_entries()
        acct = self.broker.account()
        # Past here the bar is used up: a later network error does not replay it.
        self._committed = bar
        if self.breakers.on_bar(bar.ts, acct.equity):
            self.report("breaker", "warning", reason=self.breakers.lock_reason, equity=acct.equity)
        # 3. session flatten
        pos = self._position()
        if not pos.is_flat and self.model.must_flatten(bar):
            self._close_all("session_flatten")
            pos = Position()
        # 4. decide
        self.state.equity = acct.equity
        self.state.position = pos
        self.state.push(bar, self.strategy.max_history)
        sig = self.strategy.on_bar(bar, self.state)
        if self.cfg.log_bars:
            self.report("bar", ts=bar.ts.isoformat(), close=bar.close, state=self.fsm.state.value,
                        signal=sig.action.value, regime=getattr(self.strategy, "regime", None) or None,
                        entries_blocked=self.breakers.entry_block())
        # 5. act, but never on an old bar: its prices are not the market's prices
        age = (now - bar.ts) if now is not None else None
        if self.cfg.max_bar_age is not None and age is not None and age > self.cfg.max_bar_age:
            if not self._stale_bar:
                self.report("stale_bar", "warning", bar_ts=bar.ts.isoformat(), now=now.isoformat(),
                            note="bar is older than max_bar_age; no orders sent")
            self._stale_bar = True
            return
        self._stale_bar = False
        self._act(sig, bar, acct.balance)

    # ============================================================== acting
    def _act(self, sig: Signal, bar: Bar, balance: float) -> None:
        st = self.fsm.state
        if sig.action is SignalAction.MODIFY and st is BotState.IN_POSITION and sig.stop_loss is not None:
            for b in self.store.open_brackets():
                self.broker.modify_stop(b["client_id"], sig.stop_loss)
                self.store.update_bracket(b["client_id"], stop=sig.stop_loss)
            self.report("stop_modified", stop=sig.stop_loss)
        elif sig.action is SignalAction.EXIT and st is BotState.IN_POSITION:
            self._close_all("signal")
        elif sig.is_entry:
            pos = self._position()
            if st is BotState.IN_POSITION and int(pos.side) != int(sig.side):
                self._close_all("reverse")   # exit now; a new entry needs a fresh signal
            elif st is BotState.FLAT:
                self._enter(sig, bar, balance)

    def _enter(self, sig: Signal, bar: Bar, balance: float) -> None:
        side, m = int(sig.side), self.model
        block = self.breakers.entry_block() or (None if m.entry_allowed(bar) else "session/blocked window")
        if block:
            self.report("entry_blocked", reason=block, side="long" if side > 0 else "short", tag=sig.tag)
            return
        if sig.stop_loss is None:
            self.report("entry_rejected", "warning", reason="no stop loss")
            return
        est = sig.entry_price if sig.entry_price is not None else quote(m, side, bar).close
        if (side > 0 and sig.stop_loss >= est) or (side < 0 and sig.stop_loss <= est):
            self.report("entry_rejected", "warning", reason="stop on wrong side", est=est, stop=sig.stop_loss)
            return
        risk = sig.risk_fraction or self.cfg.risk_per_trade
        qty = m.round_quantity(m.size(balance, side, est, sig.stop_loss, risk, bar))
        if qty <= 0:
            self.report("entry_rejected", reason="size rounds to zero", balance=balance)
            return
        risk_money = abs(m.pnl(est, sig.stop_loss, qty, 1, bar))
        if self.guard:
            why = self.guard(self.cfg.symbol, side, risk_money, balance)
            if why:
                self.report("entry_blocked", reason=why, side="long" if side > 0 else "short", tag=sig.tag)
                return
        legs = self._legs(qty, side, est, sig.stop_loss, sig.take_profit)
        cid = f"{self.cfg.name}-{bar.ts.strftime('%Y%m%dT%H%M%S')}-{self.bars_seen}"
        wb = WorkingBracket(cid, self.cfg.symbol, side, sig.stop_loss, legs)
        self.store.add_bracket(wb, sig.order_type.value, sig.entry_price, risk_money, sig.tag)  # write first
        self.fsm.transition(BotState.ENTRY_PENDING, cid)
        try:
            self.broker.place_bracket(BracketRequest(cid, self.cfg.symbol, side, sig.order_type,
                                                     sig.stop_loss, legs, sig.entry_price, sig.tag,
                                                     ref_price=est))
        except BrokerError as e:
            self.store.update_bracket(cid, status="rejected")
            self.fsm.transition(BotState.FLAT, "broker rejected")
            self.report("order_rejected", "error", client_id=cid, error=str(e))
            return
        self.store.set(**{f"placed_at:{cid}": self.bars_seen})
        self.report("bracket_sent", client_id=cid, symbol=self.cfg.symbol, side=side, qty=qty,
                    order_type=sig.order_type.value, entry=est, stop=sig.stop_loss,
                    legs=[[l.qty, l.target] for l in legs], risk_money=risk_money, balance=balance,
                    risk_pct=100.0 * risk_money / balance if balance else None,
                    pip_size=getattr(getattr(m, "pair", None), "pip_size", None), tag=sig.tag)

    def _legs(self, qty: float, side: int, entry: float, stop: float, target: Optional[float]) -> List[Leg]:
        rule = self.cfg.scale_out
        if rule:
            part = self.model.round_quantity(qty * rule.fraction)
            tp1 = entry + side * rule.r_multiple * abs(entry - stop)
            # Only split if the scale-out level comes before the final target;
            # otherwise the target is hit first and the backtest exits in full.
            before_target = target is None or (tp1 - target) * side < 0
            if 0 < part < qty and before_target:
                return [Leg(part, tp1), Leg(qty - part, target)]
        return [Leg(qty, target)]

    def _close_all(self, reason: str) -> None:
        for b in self.store.open_brackets():
            if b["status"] == "open":
                self.broker.close_bracket(b["client_id"])
                self.store.update_bracket(b["client_id"], status="closing")
                self.store.set(**{f"close_reason:{b['client_id']}": reason})
        if self.fsm.state is BotState.IN_POSITION:
            self.fsm.transition(BotState.EXITING, reason)

    def _expire_entries(self) -> None:
        for b in self.store.open_brackets():
            if b["status"] != "pending":
                continue
            placed = self.store.get(f"placed_at:{b['client_id']}", self.bars_seen)
            if self.bars_seen - placed >= self.cfg.entry_ttl_bars:
                try:
                    self.broker.cancel_bracket(b["client_id"])
                except BrokerError:
                    pass
                self.store.update_bracket(b["client_id"], status="cancelled")
                self.report("entry_expired", client_id=b["client_id"])
                if self.fsm.state is BotState.ENTRY_PENDING:
                    self.fsm.transition(BotState.FLAT, "entry expired")

    # =============================================================== fills
    def _apply_fill(self, f: Fill) -> None:
        b = self.store.bracket(f.client_id)
        if b is None:
            self.report("unknown_fill", "error", **f.to_dict())
            return
        if b["bot"] != self.store.bot:
            # Another bot's order on the same broker account (OANDA lists every
            # instrument's transactions to every adapter). Before 4 Dec 2026 each
            # bot applied it too: duplicated fills, multiplied P&L, and a bot
            # switching itself to "flat" when a *different* pair closed.
            return
        if self.store.has_fill(f):
            return                                # seen already (e.g. replayed after a restart)
        self.store.add_fill(f)
        self.report("fill", **f.to_dict())
        if f.kind is FillKind.ENTRY:
            self.store.update_bracket(f.client_id, status="open", fill_price=f.price)
            if self.fsm.state in (BotState.ENTRY_PENDING, BotState.RECONCILING):
                self.fsm.transition(BotState.IN_POSITION, f"entry filled {f.client_id}")
            return
        legs = [f.leg] if f.leg is not None else list(b["open_legs"])
        open_legs = [i for i in b["open_legs"] if i not in legs]
        self.store.update_bracket(f.client_id, open_legs=open_legs)
        rule = self.cfg.scale_out
        scaled = f.kind is FillKind.TARGET and f.leg == 0 and len(b["legs"]) > 1
        if scaled and open_legs and rule and b["fill_price"] is not None:
            be = b["fill_price"] + b["side"] * rule.breakeven_offset
            self.broker.modify_stop(f.client_id, be)
            self.store.update_bracket(f.client_id, stop=be)
            self.report("stop_to_breakeven", client_id=f.client_id, stop=be)
        if not open_legs:
            self._close_trade(f.client_id, f)

    def _close_trade(self, cid: str, last: Fill) -> None:
        b = self.store.bracket(cid)
        fills = self.store.fills(cid)
        entry = b["fill_price"]
        bar = self.last_bar
        exits = [x for x in fills if x["kind"] != FillKind.ENTRY.value]
        if exits and all(x["realized_pnl"] is not None for x in exits):
            gross = sum(x["realized_pnl"] for x in exits)   # broker's own number wins
        else:
            gross = sum(self.model.pnl(entry, x["price"], x["qty"], b["side"], bar) for x in exits)
        fees = sum(x["fee"] for x in fills)
        net = gross - fees
        reason = self.store.get(f"close_reason:{cid}") or last.kind.value
        qty = sum(l.qty for l in b["legs"])
        self.store.update_bracket(cid, status="closed")
        self.store.add_trade(client_id=cid, symbol=b["symbol"], side=b["side"], qty=qty,
                             entry_price=entry, exit_price=last.price, gross_pnl=gross, fees=fees,
                             net_pnl=net, exit_reason=reason, closed=last.ts.isoformat(), tag=b["tag"])
        self.report("trade_closed", client_id=cid, net_pnl=net, reason=reason, symbol=b["symbol"],
                    side=b["side"], qty=qty, entry_price=entry, exit_price=last.price,
                    risk_money=b.get("risk_money"))
        if self.breakers.on_trade_closed(net):
            self.report("breaker", "warning", reason=self.breakers.lock_reason, streak=self.breakers.streak)
        if self.fsm.state in (BotState.IN_POSITION, BotState.EXITING):
            self.fsm.transition(BotState.FLAT, f"closed {cid} ({reason})")

    # ============================================================== views
    def _position(self) -> Position:
        for b in self.store.open_brackets():
            if b["status"] in ("open", "closing"):
                tgt = [b["legs"][i].target for i in b["open_legs"]]
                return Position(side=Side(b["side"]), quantity=_open_qty(b), entry_price=b["fill_price"],
                                stop_loss=b["stop"], take_profit=tgt[-1] if tgt else None)
        return Position()


def _open_qty(b: Dict[str, Any]) -> float:
    return sum(b["legs"][i].qty for i in b["open_legs"])


def run_together(pairs: List["tuple[LiveBot, DataFeed]"], poll_seconds: float = 0.25,
                 sleep: Callable[[float], None] = _time.sleep, max_loops: Optional[int] = None) -> None:
    """Run several bots (e.g. one per FX pair) in one process, round-robin.
    One bot halting does not stop the others."""
    for bot, feed in pairs:
        bot.start(feed.warmup())
        bot._announce(feed)
    try:
        _loop_together(pairs, poll_seconds, sleep, max_loops)
    except KeyboardInterrupt:
        for bot, _ in pairs:
            if bot.fsm.state not in (BotState.HALTED, BotState.STOPPED):
                bot.stop("stopped by user (Ctrl+C)")
        return
    for bot, feed in pairs:
        if bot.fsm.state is not BotState.HALTED:
            bot.stop("run ended")


def _loop_together(pairs, poll_seconds, sleep, max_loops) -> None:
    loops = 0
    pending: Dict[int, Bar] = {}      # bars a network drop interrupted, per bot
    while True:
        live = [(b, f) for b, f in pairs if b.fsm.state not in (BotState.HALTED, BotState.STOPPED)]
        if not live or all(f.finished for _, f in live):
            break
        got = False
        for bot, feed in live:
            bar = pending.pop(id(bot), None) or bot.next_bar(feed)
            bot.watch_feed(feed)
            if bar is not None:
                if bot.try_step(bar, now=feed.now()):
                    got = True
                else:
                    pending[id(bot)] = bar
        loops += 1
        if max_loops is not None and loops >= max_loops:
            break
        if pending:
            sleep(max(poll_seconds, NETWORK_RETRY_PAUSE))
        elif not got:
            sleep(poll_seconds)
