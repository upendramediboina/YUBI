from dataclasses import dataclass, field
import math

from src.adapter import AccountState, BookSnapshot, Exchange, OrderRequest, SimExchange
from src.book import Fill, Order


@dataclass
class RiskConfig:
    max_inventory: int = 40
    max_order_size: int = 10
    max_open_orders_per_side: int = 2
    max_drawdown: float = 80.0


class RiskManager:
    def __init__(self, exchange: Exchange, trader_id: str, config: RiskConfig | None = None):
        self._exchange = exchange
        self.trader_id = trader_id
        self.config = config or RiskConfig()
        self.halted = False
        self.veto_counts: dict[str, int] = {}
        self.last_veto_reason: str | None = None

    def _veto(self, reason: str) -> None:
        self.last_veto_reason = reason
        self.veto_counts[reason] = self.veto_counts.get(reason, 0) + 1

    def get_snapshot(self) -> BookSnapshot:
        return self._exchange.get_snapshot()

    def get_account(self) -> AccountState:
        return self._exchange.get_account(self.trader_id)

    def get_fills(self, since_trade_id: int = 0) -> list[Fill]:
        return self._exchange.get_fills(self.trader_id, since_trade_id=since_trade_id)

    def cancel_all(self) -> int:
        return self._exchange.cancel_all(self.trader_id)

    def cancel_order(self, order_id: int) -> bool:
        return self._exchange.cancel_order(self.trader_id, order_id)

    def check_kill_switch(self) -> bool:
        acct = self._exchange.get_account(self.trader_id)
        if not self.halted and not acct.halted and acct.drawdown < self.config.max_drawdown:
            return False

        self.halted = True
        if isinstance(self._exchange, SimExchange):
            self._exchange.set_halted(self.trader_id, True)
        self._exchange.cancel_all(self.trader_id)

        acct = self._exchange.get_account(self.trader_id)
        if acct.inventory != 0:
            flatten_side = "SELL" if acct.inventory > 0 else "BUY"
            self._exchange.submit_order(
                self.trader_id,
                OrderRequest(side=flatten_side, qty=abs(acct.inventory), order_type="MARKET"),
            )
        return True

    def submit_order(self, req: OrderRequest) -> Order | None:
        if self.check_kill_switch():
            self._veto("halted")
            return None

        if req.side not in ("BUY", "SELL"):
            self._veto("invalid_side")
            return None

        if not isinstance(req.qty, int) or req.qty <= 0 or req.qty > self.config.max_order_size:
            self._veto("max_order_size")
            return None

        if req.order_type == "LIMIT":
            if req.price is None or not math.isfinite(req.price) or req.price <= 0:
                self._veto("invalid_price")
                return None
        elif req.order_type != "MARKET":
            self._veto("invalid_order_type")
            return None

        acct = self._exchange.get_account(self.trader_id)
        open_buys = [o for o in acct.open_orders if o.side == "BUY"]
        open_sells = [o for o in acct.open_orders if o.side == "SELL"]

        if req.side == "BUY" and len(open_buys) >= self.config.max_open_orders_per_side:
            self._veto("max_open_orders")
            return None
        if req.side == "SELL" and len(open_sells) >= self.config.max_open_orders_per_side:
            self._veto("max_open_orders")
            return None

        open_buy_qty = sum(o.remaining for o in open_buys)
        open_sell_qty = sum(o.remaining for o in open_sells)

        if req.side == "BUY" and acct.inventory + open_buy_qty + req.qty > self.config.max_inventory:
            self._veto("max_inventory")
            return None
        if req.side == "SELL" and acct.inventory - open_sell_qty - req.qty < -self.config.max_inventory:
            self._veto("max_inventory")
            return None

        if req.order_type == "LIMIT":
            assert req.price is not None
            if req.side == "BUY" and open_sells and req.price >= min(o.price for o in open_sells):
                self._veto("self_trade")
                return None
            if req.side == "SELL" and open_buys and req.price <= max(o.price for o in open_buys):
                self._veto("self_trade")
                return None
        else:
            if req.side == "BUY" and open_sells:
                self._veto("self_trade")
                return None
            if req.side == "SELL" and open_buys:
                self._veto("self_trade")
                return None

        return self._exchange.submit_order(self.trader_id, req)

    def submit_quotes(self, bid: OrderRequest | None, ask: OrderRequest | None) -> list[Order]:
        if self.check_kill_switch():
            self._veto("halted")
            return []

        if bid is not None and ask is not None:
            if (
                bid.price is None
                or ask.price is None
                or not math.isfinite(bid.price)
                or not math.isfinite(ask.price)
                or bid.price >= ask.price
            ):
                self._veto("crossed_quotes")
                return []

        orders: list[Order] = []
        for req in (bid, ask):
            if req is not None:
                order = self.submit_order(req)
                if order is not None:
                    orders.append(order)
        return orders
