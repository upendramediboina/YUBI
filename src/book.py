from bisect import bisect_left, insort
from collections import deque
from dataclasses import dataclass
import math


@dataclass
class Order:
    order_id: int
    trader_id: str
    side: str  # "BUY" or "SELL"
    price: float
    qty: int
    remaining: int
    timestamp: int


@dataclass
class Fill:
    trade_id: int
    price: float
    qty: int
    maker_order_id: int
    taker_order_id: int
    maker_id: str
    taker_id: str
    aggressor_side: str
    timestamp: int


class OrderBook:
    def __init__(self, tick_size: float = 0.01):
        if tick_size <= 0 or not math.isfinite(tick_size):
            raise ValueError("tick_size must be positive and finite")
        self.tick_size = tick_size
        self._next_order_id = 1
        self._next_trade_id = 1

        self.bids: dict[int, deque[Order]] = {}
        self.asks: dict[int, deque[Order]] = {}
        self._bid_ticks: list[int] = []  # sorted ascending; best is [-1]
        self._ask_ticks: list[int] = []  # sorted ascending; best is [0]
        self._orders: dict[int, tuple[Order, int]] = {}

        self.total_submitted_qty = 0
        self.total_filled_qty = 0
        self.total_cancelled_qty = 0

    def _to_tick(self, price: float) -> int:
        return int(round(price / self.tick_size))

    def _to_price(self, tick: int) -> float:
        return round(tick * self.tick_size, 8)

    def _validate_order(self, side: str, qty: int, price: float | None = None) -> None:
        if side not in ("BUY", "SELL"):
            raise ValueError(f"invalid side: {side}")
        if not isinstance(qty, int) or qty <= 0:
            raise ValueError(f"qty must be a positive int, got {qty}")
        if price is not None and (not math.isfinite(price) or price <= 0):
            raise ValueError(f"price must be positive and finite, got {price}")

    def add_limit_order(
        self,
        trader_id: str,
        side: str,
        price: float,
        qty: int,
        timestamp: int = 0,
    ) -> tuple[Order, list[Fill]]:
        self._validate_order(side, qty, price)
        tick = self._to_tick(price)
        if tick <= 0:
            raise ValueError("price rounds to non-positive tick")
        canon_price = self._to_price(tick)

        order = Order(
            order_id=self._next_order_id,
            trader_id=trader_id,
            side=side,
            price=canon_price,
            qty=qty,
            remaining=qty,
            timestamp=timestamp,
        )
        self._next_order_id += 1
        self.total_submitted_qty += qty

        fills = self._match(order, limit_tick=tick, timestamp=timestamp)
        if order.remaining > 0:
            self._rest_order(order, tick)
        return order, fills

    def add_market_order(
        self,
        trader_id: str,
        side: str,
        qty: int,
        timestamp: int = 0,
    ) -> tuple[Order, list[Fill]]:
        self._validate_order(side, qty, price=None)
        order = Order(
            order_id=self._next_order_id,
            trader_id=trader_id,
            side=side,
            price=0.0,
            qty=qty,
            remaining=qty,
            timestamp=timestamp,
        )
        self._next_order_id += 1
        self.total_submitted_qty += qty

        fills = self._match(order, limit_tick=None, timestamp=timestamp)
        if order.remaining > 0:
            self.total_cancelled_qty += order.remaining
            order.remaining = 0
        return order, fills

    def _match(
        self,
        taker: Order,
        limit_tick: int | None,
        timestamp: int,
    ) -> list[Fill]:
        fills: list[Fill] = []
        if taker.side == "BUY":
            while taker.remaining > 0 and self._ask_ticks:
                best_tick = self._ask_ticks[0]
                if limit_tick is not None and best_tick > limit_tick:
                    break
                fills.extend(self._match_level(taker, self.asks, self._ask_ticks, 0, best_tick, timestamp))
        else:
            while taker.remaining > 0 and self._bid_ticks:
                best_tick = self._bid_ticks[-1]
                if limit_tick is not None and best_tick < limit_tick:
                    break
                fills.extend(self._match_level(taker, self.bids, self._bid_ticks, -1, best_tick, timestamp))
        return fills

    def _match_level(
        self,
        taker: Order,
        levels: dict[int, deque[Order]],
        ticks: list[int],
        tick_index: int,
        level_tick: int,
        timestamp: int,
    ) -> list[Fill]:
        fills: list[Fill] = []
        queue = levels[level_tick]
        while taker.remaining > 0 and queue:
            maker = queue[0]
            fill_qty = min(taker.remaining, maker.remaining)
            taker.remaining -= fill_qty
            maker.remaining -= fill_qty
            self.total_filled_qty += fill_qty

            fills.append(
                Fill(
                    trade_id=self._next_trade_id,
                    price=maker.price,
                    qty=fill_qty,
                    maker_order_id=maker.order_id,
                    taker_order_id=taker.order_id,
                    maker_id=maker.trader_id,
                    taker_id=taker.trader_id,
                    aggressor_side=taker.side,
                    timestamp=timestamp,
                )
            )
            self._next_trade_id += 1

            if maker.remaining == 0:
                queue.popleft()
                self._orders.pop(maker.order_id, None)

        if not queue:
            del levels[level_tick]
            ticks.pop(tick_index)
        return fills

    def _rest_order(self, order: Order, tick: int) -> None:
        if order.side == "BUY":
            levels, ticks = self.bids, self._bid_ticks
        else:
            levels, ticks = self.asks, self._ask_ticks

        if tick not in levels:
            levels[tick] = deque()
            insort(ticks, tick)
        levels[tick].append(order)
        self._orders[order.order_id] = (order, tick)

    def cancel_order(self, order_id: int) -> bool:
        entry = self._orders.pop(order_id, None)
        if entry is None:
            return False
        order, tick = entry
        levels = self.bids if order.side == "BUY" else self.asks
        ticks = self._bid_ticks if order.side == "BUY" else self._ask_ticks

        queue = levels.get(tick)
        if queue is not None:
            try:
                queue.remove(order)
            except ValueError:
                pass
            if not queue:
                del levels[tick]
                idx = bisect_left(ticks, tick)
                if idx < len(ticks) and ticks[idx] == tick:
                    ticks.pop(idx)

        self.total_cancelled_qty += order.remaining
        order.remaining = 0
        return True

    def best_bid(self) -> float | None:
        if not self._bid_ticks:
            return None
        return self._to_price(self._bid_ticks[-1])

    def best_ask(self) -> float | None:
        if not self._ask_ticks:
            return None
        return self._to_price(self._ask_ticks[0])

    def best_bid_size(self) -> int:
        if not self._bid_ticks:
            return 0
        return sum(o.remaining for o in self.bids[self._bid_ticks[-1]])

    def best_ask_size(self) -> int:
        if not self._ask_ticks:
            return 0
        return sum(o.remaining for o in self.asks[self._ask_ticks[0]])

    def mid_price(self) -> float | None:
        bid = self.best_bid()
        ask = self.best_ask()
        if bid is None or ask is None:
            return None
        return 0.5 * (bid + ask)

    def spread(self) -> float | None:
        bid = self.best_bid()
        ask = self.best_ask()
        if bid is None or ask is None:
            return None
        return round(ask - bid, 8)

    def open_orders_for(self, trader_id: str) -> list[Order]:
        return [o for o, _ in self._orders.values() if o.trader_id == trader_id]

    def total_resting_qty(self) -> int:
        return sum(o.remaining for o, _ in self._orders.values())

    def depth(self, levels: int = 5) -> tuple[list[tuple[float, int]], list[tuple[float, int]]]:
        bid_depth = [
            (self._to_price(t), sum(o.remaining for o in self.bids[t]))
            for t in reversed(self._bid_ticks[-levels:])
        ]
        ask_depth = [
            (self._to_price(t), sum(o.remaining for o in self.asks[t]))
            for t in self._ask_ticks[:levels]
        ]
        return bid_depth, ask_depth
