from datetime import date, datetime, timezone
from types import SimpleNamespace as NS

import pytest

from quant_lab.core.data import bars_from_dataframe
from quant_lab.core.live import BracketRequest, FillKind, Leg, ReplayFeed
from quant_lab.core.types import OrderType
from quant_lab.futures.config import get_contract
from quant_lab.futures.data.synthetic import synthetic_intraday
from quant_lab.futures.engine import run_backtest
from quant_lab.futures.execution import build_futures_bot, live_contract_month
from quant_lab.futures.execution.ib_gateway import IBGatewayAdapter
from quant_lab.futures.strategies import OpeningRangeBreakout


def test_futures_paper_bot_tracks_backtest_exit_by_exit():
    spec = get_contract("MES")
    data = list(bars_from_dataframe(synthetic_intraday(spec, days=20, bar_minutes=5), symbol="MES",
                                    tz="America/Chicago"))
    bt = run_backtest(OpeningRangeBreakout(), data, spec)
    bot, broker = build_futures_bot(OpeningRangeBreakout(), spec, db_path=":memory:")
    bot.run(ReplayFeed(data, hooks=[broker.on_bar]))
    live = bot.store.trades()
    assert len(bt.trades) == len(live) > 3
    assert [t.exit_reason for t in bt.trades] == [t["exit_reason"] for t in live]
    # Session flatten fills at the next bar's open live (the backtest uses the
    # close), so P&L may differ by a few ticks per flattened trade.
    assert abs(sum(t.net_pnl for t in bt.trades) - sum(t["net_pnl"] for t in live)) < 25 * len(live)


def test_live_contract_month_rolls_before_expiry():
    spec = get_contract("MES")
    assert live_contract_month(spec, date(2026, 11, 28)) == "202612"
    assert live_contract_month(spec, date(2026, 12, 14)) == "202703"


# --------------------------------------------------------------- IB fake
class Order:
    def __init__(self, kind, action, qty, price=None):
        self.kind, self.action, self.totalQuantity = kind, action, qty
        self.lmtPrice = price if kind == "LMT" else None
        self.auxPrice = price if kind == "STP" else None
        self.orderRef, self.parentId, self.transmit, self.orderId, self.tif = "", 0, True, 0, ""


class FakeLib:
    MarketOrder = staticmethod(lambda a, q: Order("MKT", a, q))
    LimitOrder = staticmethod(lambda a, q, p: Order("LMT", a, q, p))
    StopOrder = staticmethod(lambda a, q, p: Order("STP", a, q, p))
    Future = staticmethod(lambda **kw: NS(**kw))


class FakeIB:
    def __init__(self):
        self.placed, self._id, self.fill_list = [], 0, []
        self.client = NS(getReqId=self._next)

    def _next(self):
        self._id += 1
        return self._id

    def isConnected(self): return True
    def qualifyContracts(self, c): return [c]
    def placeOrder(self, c, o):
        if o not in self.placed:   # re-placing an order modifies it in place
            self.placed.append(o)
    def openTrades(self):
        return [NS(order=o, orderStatus=NS(status="Submitted"), contract=None) for o in self.placed]
    def fills(self): return self.fill_list


def test_ib_bracket_is_parent_plus_oca_children_per_leg():
    ib = FakeIB()
    ad = IBGatewayAdapter(ib=ib, ib_module=FakeLib, today=lambda: date(2026, 11, 28))
    ad.connect()
    ad.place_bracket(BracketRequest("MES-1", "MES", 1, OrderType.MARKET, 4990.0,
                                    [Leg(2, 5015.0), Leg(2, 5030.0)]))
    ad.place_bracket(BracketRequest("MES-1", "MES", 1, OrderType.MARKET, 4990.0, [Leg(4, None)]))  # idempotent
    refs = [(o.orderRef, o.kind, o.action, o.transmit) for o in ib.placed]
    assert refs == [
        ("MES-1:L0:entry", "MKT", "BUY", False), ("MES-1:L0:tp", "LMT", "SELL", False),
        ("MES-1:L0:sl", "STP", "SELL", True),
        ("MES-1:L1:entry", "MKT", "BUY", False), ("MES-1:L1:tp", "LMT", "SELL", False),
        ("MES-1:L1:sl", "STP", "SELL", True)]
    parent = ib.placed[0]
    assert ib.placed[1].parentId == ib.placed[2].parentId == parent.orderId
    assert ad.contract("MES").lastTradeDateOrContractMonth == "202612"
    assert ad.working_brackets() == ["MES-1"]
    ad.modify_stop("MES-1", 5000.25)
    assert [o.auxPrice for o in ib.placed if o.orderRef.endswith(":sl")] == [5000.25, 5000.25]


def test_ib_fills_map_back_by_order_ref_and_merge_entries():
    ib = FakeIB()
    ad = IBGatewayAdapter(ib=ib, ib_module=FakeLib)
    t = datetime(2026, 11, 30, 15, 0, tzinfo=timezone.utc)
    ex = lambda i, ref, side, px: NS(execution=NS(execId=str(i), orderRef=ref, side=side, shares=2, price=px),
                                     commissionReport=NS(commission=0.95), time=t)
    ib.fill_list = [ex(1, "MES-1:L0:entry", "BOT", 5000.0), ex(2, "MES-1:L1:entry", "BOT", 5000.5),
                    ex(3, "MES-1:L0:tp", "SLD", 5015.0), ex(4, "manual", "BOT", 1.0)]
    fills = ad.poll_fills()
    assert [(f.kind, f.leg, f.qty) for f in fills] == [(FillKind.ENTRY, None, 4), (FillKind.TARGET, 0, 2)]
    assert fills[0].price == pytest.approx(5000.25) and fills[0].fee == pytest.approx(1.9)
    assert ad.poll_fills() == []                                  # each execution reported once


def test_run_futures_bot_paper_smoke(tmp_path):
    import run_futures_bot
    assert run_futures_bot.main(["--days", "5", "--db", str(tmp_path / "futures_state.db")]) == 0
