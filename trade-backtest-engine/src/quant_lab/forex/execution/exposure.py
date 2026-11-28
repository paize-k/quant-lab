"""Currency-exposure cap across FX pairs.

Every FX trade is two currency bets at once. Long EUR/USD is long EUR and
short USD. Long EUR/USD, long GBP/USD and short USD/CHF look like three
trades, but all three are short USD: one USD move hits them together.

We measure each open trade's risk (money lost at its stop, as a fraction of
equity) and add it, with a sign, to both of its currencies:

    long  BASE/QUOTE:  BASE += r,  QUOTE -= r
    short BASE/QUOTE:  BASE -= r,  QUOTE += r

A new trade is blocked if it would push any currency's |net risk| above the
cap (default 1% of equity: two 0.5% trades in the same direction). Trades
that *reduce* a currency's net exposure are always allowed.

The guard reads open brackets from the shared ``forex_state.db``, so bots
running on different pairs see each other.
"""

from __future__ import annotations

from typing import Dict, Optional

from quant_lab.core.live.store import StateStore
from quant_lab.forex.config.pairs import get_pair
from quant_lab.forex.config.risk import ForexRiskLimits


def currency_exposure(store: StateStore, equity: float) -> Dict[str, float]:
    out: Dict[str, float] = {}
    if equity <= 0:
        return out
    for b in store.open_brackets(all_bots=True):
        pair = get_pair(b["symbol"], profile=None)
        r = b["risk_money"] / equity * b["side"]
        out[pair.base] = out.get(pair.base, 0.0) + r
        out[pair.quote] = out.get(pair.quote, 0.0) - r
    return out


class CurrencyExposureGuard:
    def __init__(self, store: StateStore, limits: ForexRiskLimits) -> None:
        self.store, self.limits = store, limits

    def __call__(self, symbol: str, side: int, risk_money: float, equity: float) -> Optional[str]:
        pair = get_pair(symbol, profile=None)
        now = currency_exposure(self.store, equity)
        r = risk_money / equity * side if equity > 0 else float("inf")
        for ccy, delta in ((pair.base, r), (pair.quote, -r)):
            before = now.get(ccy, 0.0)
            after = before + delta
            cap = self.limits.currency_cap(ccy)
            if abs(after) > cap + 1e-12 and abs(after) > abs(before):
                return f"{ccy} net risk {after:+.3%} of equity would exceed the {cap:.2%} cap"
        return None
