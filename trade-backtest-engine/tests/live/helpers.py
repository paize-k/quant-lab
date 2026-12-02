from datetime import timedelta

from quant_lab.core import BaseStrategy, Bar, Signal
from quant_lab.core.types import Position

from tests.live.conftest import T0


def bars(ohlc, start=T0, minutes=15, symbol="X"):
    return [Bar(ts=start + timedelta(minutes=minutes * (i + 1)), open=o, high=h, low=l, close=c, symbol=symbol)
            for i, (o, h, l, c) in enumerate(ohlc)]


def flat(n, px=100.0, start=T0, symbol="X"):
    return bars([(px, px + 0.5, px - 0.5, px)] * n, start=start, symbol=symbol)


class Model:
    """1 unit = 1 money per point, no costs; sizes to risk."""

    def entry_allowed(self, bar): return True
    def must_flatten(self, bar): return False
    def fill_price(self, side, price, bar, order_type): return price
    def size(self, equity, side, entry, stop, risk, bar): return (equity * risk) / abs(entry - stop)
    def round_quantity(self, q): return float(int(q))
    def fees(self, qty, price, bar): return 0.0
    def pnl(self, entry, exit, qty, side, bar): return (exit - entry) * side * qty
    def carry(self, position: Position, prev, bar): return 0.0


class Script(BaseStrategy):
    """Emits a pre-set signal at given bar indexes (counted from 0)."""

    name = "script"
    default_params = {"plan": {}}

    def on_bar(self, bar, state):
        return self.params["plan"].get(state.bar_index, Signal.hold())
