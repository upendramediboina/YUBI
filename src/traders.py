from collections import deque
import math
import numpy as np

from src.adapter import Exchange, OrderRequest


def round_to_tick(price: float, tick_size: float) -> float:
    return round(round(price / tick_size) * tick_size, 8)


class NoiseTrader:
    def __init__(
        self,
        trader_id: str,
        tick_size: float = 0.01,
        buy_prob: float = 0.5,
        max_resting: int = 30,
    ):
        self.trader_id = trader_id
        self.tick_size = tick_size
        self.buy_prob = buy_prob
        self.max_resting = max_resting
        self._order_ids: deque[int] = deque()

    def step(self, exchange: Exchange, rng: np.random.Generator, ref_price: float) -> None:
        snap = exchange.get_snapshot()
        mid = snap.mid if snap.mid is not None else snap.mark_price
        center = 0.7 * mid + 0.3 * ref_price

        # Trim oldest resting noise orders so book depth stays realistic.
        while len(self._order_ids) > self.max_resting:
            old_id = self._order_ids.popleft()
            exchange.cancel_order(self.trader_id, old_id)

        n_limits = int(rng.integers(1, 4))
        for _ in range(n_limits):
            side = "BUY" if rng.random() < self.buy_prob else "SELL"
            offset_ticks = int(rng.integers(3, 10))
            if side == "BUY":
                price = round_to_tick(center - offset_ticks * self.tick_size, self.tick_size)
            else:
                price = round_to_tick(center + offset_ticks * self.tick_size, self.tick_size)
            price = max(self.tick_size, price)
            qty = int(rng.integers(2, 7))
            order = exchange.submit_order(
                self.trader_id, OrderRequest(side=side, qty=qty, price=price, order_type="LIMIT")
            )
            if order is not None and order.remaining > 0:
                self._order_ids.append(order.order_id)

        n_markets = 1 if rng.random() < 0.85 else 2
        for _ in range(n_markets):
            side = "BUY" if rng.random() < self.buy_prob else "SELL"
            qty = int(rng.integers(1, 6))
            exchange.submit_order(
                self.trader_id, OrderRequest(side=side, qty=qty, order_type="MARKET")
            )


class InformedTrader:
    def __init__(
        self,
        trader_id: str,
        tick_size: float = 0.01,
        arrival_prob: float = 0.2,
        edge_ticks: float = 2.0,
    ):
        self.trader_id = trader_id
        self.tick_size = tick_size
        self.arrival_prob = arrival_prob
        self.edge_ticks = edge_ticks

    def step(self, exchange: Exchange, rng: np.random.Generator, future_fundamental: float) -> None:
        if rng.random() > self.arrival_prob:
            return
        snap = exchange.get_snapshot()
        threshold = self.edge_ticks * self.tick_size

        if snap.best_ask is not None and future_fundamental - snap.best_ask > threshold:
            qty = int(rng.integers(2, 8))
            limit_px = round_to_tick(future_fundamental - self.tick_size, self.tick_size)
            if limit_px >= snap.best_ask:
                exchange.submit_order(
                    self.trader_id, OrderRequest(side="BUY", qty=qty, price=limit_px, order_type="LIMIT")
                )
        elif snap.best_bid is not None and snap.best_bid - future_fundamental > threshold:
            qty = int(rng.integers(2, 8))
            limit_px = round_to_tick(future_fundamental + self.tick_size, self.tick_size)
            if limit_px <= snap.best_bid:
                exchange.submit_order(
                    self.trader_id, OrderRequest(side="SELL", qty=qty, price=limit_px, order_type="LIMIT")
                )


class MomentumTrader:
    def __init__(
        self,
        trader_id: str,
        tick_size: float = 0.01,
        arrival_prob: float = 0.15,
        ema_alpha: float = 0.25,
        threshold_ticks: float = 2.0,
    ):
        self.trader_id = trader_id
        self.tick_size = tick_size
        self.arrival_prob = arrival_prob
        self.ema_alpha = ema_alpha
        self.threshold_ticks = threshold_ticks
        self._ema_mid: float | None = None

    def step(self, exchange: Exchange, rng: np.random.Generator) -> None:
        snap = exchange.get_snapshot()
        mid = snap.mid if snap.mid is not None else snap.mark_price
        if self._ema_mid is None:
            self._ema_mid = mid
            return

        signal = mid - self._ema_mid
        self._ema_mid = (1.0 - self.ema_alpha) * self._ema_mid + self.ema_alpha * mid

        if rng.random() > self.arrival_prob:
            return
        threshold = self.threshold_ticks * self.tick_size
        if signal > threshold:
            qty = int(rng.integers(1, 5))
            exchange.submit_order(self.trader_id, OrderRequest(side="BUY", qty=qty, order_type="MARKET"))
        elif signal < -threshold:
            qty = int(rng.integers(1, 5))
            exchange.submit_order(self.trader_id, OrderRequest(side="SELL", qty=qty, order_type="MARKET"))


class FixedSpreadMM:
    def __init__(
        self,
        exchange: Exchange,
        trader_id: str = "fixed_mm",
        tick_size: float = 0.01,
        half_spread: float = 0.03,
        quote_size: int = 5,
        max_inventory: int = 50,
    ):
        self.exchange = exchange
        self.trader_id = trader_id
        self.tick_size = tick_size
        self.half_spread = half_spread
        self.quote_size = quote_size
        self.max_inventory = max_inventory
        self._last_mid: float = 100.0

    def on_step(self) -> None:
        self.exchange.cancel_all(self.trader_id)
        snap = self.exchange.get_snapshot()
        acct = self.exchange.get_account(self.trader_id)
        center = snap.mid if snap.mid is not None else snap.mark_price
        if math.isfinite(center) and center > 0:
            self._last_mid = center
        else:
            center = self._last_mid

        bid = round_to_tick(center - self.half_spread, self.tick_size)
        ask = round_to_tick(center + self.half_spread, self.tick_size)
        if bid >= ask:
            ask = round_to_tick(bid + self.tick_size, self.tick_size)

        if bid > 0 and acct.inventory + self.quote_size <= self.max_inventory:
            self.exchange.submit_order(
                self.trader_id, OrderRequest(side="BUY", qty=self.quote_size, price=bid, order_type="LIMIT")
            )
        if acct.inventory - self.quote_size >= -self.max_inventory:
            self.exchange.submit_order(
                self.trader_id, OrderRequest(side="SELL", qty=self.quote_size, price=ask, order_type="LIMIT")
            )


class InventorySkewMM:
    def __init__(
        self,
        exchange: Exchange,
        trader_id: str = "skew_mm",
        tick_size: float = 0.01,
        half_spread: float = 0.03,
        skew_per_unit: float = 0.002,
        quote_size: int = 5,
        max_inventory: int = 50,
    ):
        self.exchange = exchange
        self.trader_id = trader_id
        self.tick_size = tick_size
        self.half_spread = half_spread
        self.skew_per_unit = skew_per_unit
        self.quote_size = quote_size
        self.max_inventory = max_inventory
        self._last_mid: float = 100.0

    def on_step(self) -> None:
        self.exchange.cancel_all(self.trader_id)
        snap = self.exchange.get_snapshot()
        acct = self.exchange.get_account(self.trader_id)
        center = snap.mid if snap.mid is not None else snap.mark_price
        if math.isfinite(center) and center > 0:
            self._last_mid = center
        else:
            center = self._last_mid

        skewed = center - self.skew_per_unit * acct.inventory
        bid = round_to_tick(skewed - self.half_spread, self.tick_size)
        ask = round_to_tick(skewed + self.half_spread, self.tick_size)
        if bid >= ask:
            ask = round_to_tick(bid + self.tick_size, self.tick_size)

        if bid > 0 and acct.inventory + self.quote_size <= self.max_inventory:
            self.exchange.submit_order(
                self.trader_id, OrderRequest(side="BUY", qty=self.quote_size, price=bid, order_type="LIMIT")
            )
        if acct.inventory - self.quote_size >= -self.max_inventory:
            self.exchange.submit_order(
                self.trader_id, OrderRequest(side="SELL", qty=self.quote_size, price=ask, order_type="LIMIT")
            )
