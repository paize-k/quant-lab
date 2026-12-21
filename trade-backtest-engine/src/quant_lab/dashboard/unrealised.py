"""Unrealised (open) P&L of the bots' open trades.

*Realised* P&L is money already booked: a trade closed, the difference
between entry and exit is in the balance. *Unrealised* P&L is what an open
trade would make or lose if it were closed at the current price. It moves with
every tick and becomes realised only when the trade closes.

Two sources, best first:

1. **OANDA** (``source="oanda"``). ``GET /v3/accounts/{id}/openTrades`` returns
   each open trade's ``unrealizedPL``, already converted into the account's
   currency at the current price. Each trade carries the bot's order id in
   ``clientExtensions.id`` (``<client_id>:L<leg>``), so the legs add up to one
   number per bot order. This is the number the OANDA app shows.
2. **Estimate from the last bar** (``source="estimate"``), when OANDA can't be
   asked (no token in .env, network down, or a paper run):

       open P&L ≈ side × (last close − fill price) × open size

   in the instrument's *quote* currency (USD for EUR/USD and XAU/USD, JPY for
   USD/JPY), at the last closed bar, not the live price. The dashboard marks it
   "est.". Example: long 1,000 EUR/USD filled at 1.1000, last close 1.1025 →
   +1 × 0.0025 × 1,000 = +2.50 USD.

Only GET requests are sent: the dashboard can't change anything at OANDA.
"""

from __future__ import annotations

from typing import Callable, Dict, Mapping, Optional

import pandas as pd

from quant_lab.core.env import find_env_file, parse_env

CLOSED_AT_BROKER = "closed at OANDA"

# Which OANDA (sub-)account each bot's state file trades on (run_forex_bot.py).
ACCOUNT_ENV = {"forex_state.db": "OANDA_ACCOUNT_ID", "forex_donchian.db": "OANDA_DONCHIAN_ACCOUNT_ID",
               "forex_orb.db": "OANDA_ORB_ACCOUNT_ID", "forex_gold.db": "OANDA_GOLD_ACCOUNT_ID",
               "forex_ibs.db": "OANDA_ACCOUNT_ID"}   # IBS reuses the stopped hybrid bot's account
# Must match run_forex_bot.DEFAULTS (tests/dashboard/test_unrealised.py checks it).


def credentials(db_name: str, env: Optional[Mapping[str, str]] = None) -> Optional[Dict[str, str]]:
    """Token and account id for ``db_name``, read from .env without copying
    the file into this process's environment (the dashboard's own settings,
    such as its password, must not change because of it)."""
    if env is None:
        path = find_env_file()
        env = parse_env(path.read_text(encoding="utf-8-sig")) if path else {}
    key = ACCOUNT_ENV.get(db_name)
    token, acct = env.get("OANDA_API_TOKEN"), env.get(key or "")
    if not (key and token and acct):
        return None
    return {"token": token, "account_id": acct}


def oanda_open_pnl(token: str, account_id: str, request: Optional[Callable] = None) -> Dict[str, float]:
    """``{client_id: unrealised P&L in account currency}`` for every open
    trade on the account that a bot placed. ``request`` is for tests."""
    if request is None:
        from quant_lab.forex.execution.oanda import OandaClient
        c = OandaClient(token=token, account_id=account_id, timeout=4.0, retries=1, on_retry=None)
        request = c.request
    trades = request("GET", "/v3/accounts/{acct}/openTrades").get("trades", [])
    out: Dict[str, float] = {}
    for t in trades:
        ext = (t.get("clientExtensions") or {}).get("id", "")
        cid = ext.rsplit(":L", 1)[0] if ":L" in ext else None
        if cid:
            out[cid] = out.get(cid, 0.0) + float(t.get("unrealizedPL", 0) or 0)
    return out


def estimate(held: pd.DataFrame, last_close: Optional[float]) -> Dict[str, float]:
    """Last-bar estimate per client_id (quote currency), see module doc."""
    if held.empty or last_close is None:
        return {}
    out = {}
    for _, r in held.iterrows():
        if pd.isna(r.get("fill")):
            continue
        side = 1 if r["side"] == "long" else -1
        out[r["client_id"]] = side * (float(last_close) - float(r["fill"])) * float(r["open_qty"])
    return out


def attach(held: pd.DataFrame, broker: Optional[Dict[str, float]], est: Dict[str, float]) -> pd.DataFrame:
    """Add ``open_pnl`` and ``pnl_source`` columns to the held trades: OANDA's
    number where it has one for that order, else the estimate."""
    held = held.copy()
    if held.empty:
        return held.assign(open_pnl=pd.Series(dtype=float), pnl_source=pd.Series(dtype=str))
    vals, srcs = [], []
    for cid, src in zip(held["client_id"], held.get("source", [None] * len(held))):
        if broker is not None and cid in broker:
            vals.append(broker[cid]); srcs.append("oanda")
        elif broker is not None and str(src or "").startswith("oanda"):
            # OANDA answered and this order isn't open there: it was closed at
            # the broker (stop, target, kill switch) while the bot wasn't
            # running to record it. Not counted as open.
            vals.append(None); srcs.append(CLOSED_AT_BROKER)
        elif cid in est:
            vals.append(est[cid]); srcs.append("estimate")
        else:
            vals.append(None); srcs.append("")
    return held.assign(open_pnl=vals, pnl_source=srcs)


def total(held_with_pnl: pd.DataFrame) -> Dict[str, object]:
    """``{"pnl": sum or None, "estimated": any estimate used, "n": open
    trades, "closed_at_broker": orders the bot still thinks are open but
    OANDA has closed}``. Those last ones are left out of the sum and count."""
    if held_with_pnl.empty or "open_pnl" not in held_with_pnl:
        return {"pnl": 0.0, "estimated": False, "n": 0, "closed_at_broker": 0}
    gone = held_with_pnl["pnl_source"] == CLOSED_AT_BROKER
    held_with_pnl = held_with_pnl[~gone]
    n = len(held_with_pnl)
    if n == 0:
        return {"pnl": 0.0, "estimated": False, "n": 0, "closed_at_broker": int(gone.sum())}
    v = held_with_pnl["open_pnl"].dropna()
    if v.empty:
        return {"pnl": None, "estimated": False, "n": n, "closed_at_broker": int(gone.sum())}
    return {"pnl": float(v.sum()), "estimated": bool((held_with_pnl["pnl_source"] == "estimate").any()), "n": n,
            "closed_at_broker": int(gone.sum())}
