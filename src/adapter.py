from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass, field

from src.book import Fill, Order, OrderBook


@dataclass
class OrderRequest:
    side: str  # "BUY" or "SELL"
    qty: int
    price: float | None = None
    order_type: str = "LIMIT"  # "LIMIT" or "MARKET"


@dataclass
class BookSnapshot:
    timestamp: int
    best_bid: float | None
    best_ask: float | None
    bid_size: int
    ask_size: int
    mid: float | None
    mark_price: float
    last_trade_price: float | None
    recent_trades: list[Fill]


@dataclass
class AccountState:
    cash: float
    inventory: int
    realized_pnl: float
    unrealized_pnl: float
    total_pnl: float
    peak_pnl: float
    drawdown: float
    open_orders: list[Order]
    halted: bool


@dataclass
class _TraderLedger:
    cash: float = 0.0
    inventory: int = 0
    avg_cost: float = 0.0
    realized_pnl: float = 0.0
    peak_pnl: float = 0.0
    halted: bool = False
    fills: list[Fill] = field(default_factory=list)


class Exchange(ABC):
    @abstractmethod
    def get_snapshot(self) -> BookSnapshot:
        pass

    @abstractmethod
    def get_account(self, trader_id: str) -> AccountState:
        pass

    @abstractmethod
    def submit_order(self, trader_id: str, req: OrderRequest) -> Order | None:
        pass

    @abstractmethod
    def cancel_order(self, trader_id: str, order_id: int) -> bool:
        pass

    @abstractmethod
    def cancel_all(self, trader_id: str) -> int:
        pass

    @abstractmethod
    def get_fills(self, trader_id: str, since_trade_id: int = 0) -> list[Fill]:
        pass


class SimExchange(Exchange):
    def __init__(self, tick_size: float = 0.01, initial_price: float = 100.0, trade_window: int = 100):
        self.book = OrderBook(tick_size=tick_size)
        self.initial_price = initial_price
        self.timestamp = 0
        self.last_trade_price: float | None = None
        self._recent_trades: deque[Fill] = deque(maxlen=trade_window)
        self._ledgers: dict[str, _TraderLedger] = {}
        self._submitted_qty: dict[str, int] = {}

    def _ledger(self, trader_id: str) -> _TraderLedger:
        if trader_id not in self._ledgers:
            self._ledgers[trader_id] = _TraderLedger()
        return self._ledgers[trader_id]

    def mark_price(self) -> float:
        mid = self.book.mid_price()
        if mid is not None:
            return mid
        if self.last_trade_price is not None:
            return self.last_trade_price
        bid = self.book.best_bid()
        if bid is not None:
            return bid
        ask = self.book.best_ask()
        if ask is not None:
            return ask
        return self.initial_price

    def advance_time(self, timestamp: int) -> None:
        self.timestamp = timestamp
        self.update_marks()

    def update_marks(self) -> None:
        mark = self.mark_price()
        for ledger in self._ledgers.values():
            unrealized = ledger.inventory * (mark - ledger.avg_cost) if ledger.inventory != 0 else 0.0
            total = ledger.realized_pnl + unrealized
            if total > ledger.peak_pnl:
                ledger.peak_pnl = total

    def get_snapshot(self) -> BookSnapshot:
        return BookSnapshot(
            timestamp=self.timestamp,
            best_bid=self.book.best_bid(),
            best_ask=self.book.best_ask(),
            bid_size=self.book.best_bid_size(),
            ask_size=self.book.best_ask_size(),
            mid=self.book.mid_price(),
            mark_price=self.mark_price(),
            last_trade_price=self.last_trade_price,
            recent_trades=list(self._recent_trades),
        )

    def get_account(self, trader_id: str) -> AccountState:
        ledger = self._ledger(trader_id)
        mark = self.mark_price()
        unrealized = ledger.inventory * (mark - ledger.avg_cost) if ledger.inventory != 0 else 0.0
        total = ledger.realized_pnl + unrealized
        if total > ledger.peak_pnl:
            ledger.peak_pnl = total
        drawdown = max(0.0, ledger.peak_pnl - total)
        return AccountState(
            cash=ledger.cash,
            inventory=ledger.inventory,
            realized_pnl=ledger.realized_pnl,
            unrealized_pnl=unrealized,
            total_pnl=total,
            peak_pnl=ledger.peak_pnl,
            drawdown=drawdown,
            open_orders=self.book.open_orders_for(trader_id),
            halted=ledger.halted,
        )

    def set_halted(self, trader_id: str, halted: bool = True) -> None:
        self._ledger(trader_id).halted = halted

    def submitted_qty(self, trader_id: str) -> int:
        return self._submitted_qty.get(trader_id, 0)

    def submit_order(self, trader_id: str, req: OrderRequest) -> Order | None:
        self._submitted_qty[trader_id] = self._submitted_qty.get(trader_id, 0) + req.qty
        if req.order_type == "MARKET":
            order, fills = self.book.add_market_order(
                trader_id=trader_id,
                side=req.side,
                qty=req.qty,
                timestamp=self.timestamp,
            )
        elif req.order_type == "LIMIT":
            if req.price is None:
                raise ValueError("LIMIT order requires price")
            order, fills = self.book.add_limit_order(
                trader_id=trader_id,
                side=req.side,
                price=req.price,
                qty=req.qty,
                timestamp=self.timestamp,
            )
        else:
            raise ValueError(f"unsupported order_type: {req.order_type}")

        for fill in fills:
            self._apply_fill(fill)
            self._recent_trades.append(fill)
            self.last_trade_price = fill.price

        return order

    def _apply_fill(self, fill: Fill) -> None:
        taker_delta = fill.qty if fill.aggressor_side == "BUY" else -fill.qty
        maker_delta = -taker_delta
        self._update_position(self._ledger(fill.maker_id), maker_delta, fill.price, fill)
        self._update_position(self._ledger(fill.taker_id), taker_delta, fill.price, fill)

    def _update_position(self, ledger: _TraderLedger, dq: int, price: float, fill: Fill) -> None:
        ledger.cash -= dq * price
        q = ledger.inventory
        if q == 0 or (q > 0 and dq > 0) or (q < 0 and dq < 0):
            new_abs = abs(q) + abs(dq)
            ledger.avg_cost = (abs(q) * ledger.avg_cost + abs(dq) * price) / new_abs
            ledger.inventory = q + dq
        else:
            closed = min(abs(q), abs(dq))
            if q > 0:
                ledger.realized_pnl += closed * (price - ledger.avg_cost)
            else:
                ledger.realized_pnl += closed * (ledger.avg_cost - price)
            new_q = q + dq
            if new_q == 0:
                ledger.avg_cost = 0.0
            elif (q > 0 and new_q < 0) or (q < 0 and new_q > 0):
                ledger.avg_cost = price
            ledger.inventory = new_q

        ledger.fills.append(fill)

    def cancel_order(self, trader_id: str, order_id: int) -> bool:
        entry = self.book._orders.get(order_id)
        if entry is None or entry[0].trader_id != trader_id:
            return False
        return self.book.cancel_order(order_id)

    def cancel_all(self, trader_id: str) -> int:
        cancelled = 0
        for order in self.book.open_orders_for(trader_id):
            if self.book.cancel_order(order.order_id):
                cancelled += 1
        return cancelled

    def get_fills(self, trader_id: str, since_trade_id: int = 0) -> list[Fill]:
        return [f for f in self._ledger(trader_id).fills if f.trade_id > since_trade_id]


class LiveExchange(Exchange):
    """
    Stub adapter documenting what a live tournament exchange integration needs.

    A production implementation would:
    - Authenticate requests with API keys / HMAC signatures and manage session tokens.
    - Maintain a local L2 order book via WebSocket depth deltas with sequence-number
      validation and REST snapshot resynchronization on gaps.
    - Map internal client_order_id values to exchange-assigned order_id strings and
      reconcile asynchronous ack/fill/cancel events.
    - Respect exchange rate limits, tick/lot precision filters, and cancel-on-disconnect
      heartbeats.
    """

    def __init__(self, endpoint: str, api_key: str = ""):
        self.endpoint = endpoint
        self.api_key = api_key

    def get_snapshot(self) -> BookSnapshot:
        raise NotImplementedError("LiveExchange requires tournament WebSocket/REST feed")

    def get_account(self, trader_id: str) -> AccountState:
        raise NotImplementedError("LiveExchange requires authenticated account endpoint")

    def submit_order(self, trader_id: str, req: OrderRequest) -> Order | None:
        raise NotImplementedError("LiveExchange requires signed order-entry REST/WS call")

    def cancel_order(self, trader_id: str, order_id: int) -> bool:
        raise NotImplementedError("LiveExchange requires signed cancel endpoint")

    def cancel_all(self, trader_id: str) -> int:
        raise NotImplementedError("LiveExchange requires bulk cancel endpoint")

    def get_fills(self, trader_id: str, since_trade_id: int = 0) -> list[Fill]:
        raise NotImplementedError("LiveExchange requires authenticated fills stream")
