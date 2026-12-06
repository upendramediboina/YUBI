import numpy as np
import pytest

from src.book import OrderBook


def test_price_time_priority():
    book = OrderBook(tick_size=0.01)
    o1, _ = book.add_limit_order("maker1", "SELL", 100.02, 5, timestamp=1)
    o2, _ = book.add_limit_order("maker2", "SELL", 100.01, 3, timestamp=2)
    o3, _ = book.add_limit_order("maker3", "SELL", 100.01, 4, timestamp=3)

    _, fills = book.add_limit_order("taker", "BUY", 100.02, 9, timestamp=4)
    assert [(f.maker_order_id, f.price, f.qty) for f in fills] == [
        (o2.order_id, 100.01, 3),
        (o3.order_id, 100.01, 4),
        (o1.order_id, 100.02, 2),
    ]
    assert book.best_ask() == 100.02
    assert book.best_ask_size() == 3


def test_partial_fill_and_cancel_of_remainder():
    book = OrderBook(tick_size=0.01)
    o1, _ = book.add_limit_order("m1", "BUY", 100.00, 10, timestamp=1)
    _, fills = book.add_market_order("t1", "SELL", 4, timestamp=2)
    assert len(fills) == 1
    assert fills[0].qty == 4
    assert o1.remaining == 6
    assert book.best_bid_size() == 6

    assert book.cancel_order(o1.order_id) is True
    assert book.cancel_order(o1.order_id) is False
    assert book.best_bid() is None
    assert book.total_resting_qty() == 0


def test_cancel_already_filled_or_missing():
    book = OrderBook(tick_size=0.01)
    o1, _ = book.add_limit_order("m1", "SELL", 50.00, 5, timestamp=1)
    book.add_market_order("t1", "BUY", 5, timestamp=2)
    assert book.cancel_order(o1.order_id) is False
    assert book.cancel_order(99999) is False


def test_market_order_unfilled_remainder_does_not_rest():
    book = OrderBook(tick_size=0.01)
    book.add_limit_order("m1", "SELL", 100.00, 3, timestamp=1)
    order, fills = book.add_market_order("t1", "BUY", 10, timestamp=2)
    assert sum(f.qty for f in fills) == 3
    assert order.remaining == 0
    assert book.total_resting_qty() == 0
    assert book.best_bid() is None
    assert book.best_ask() is None


def test_no_crossed_book_and_quantity_conservation():
    rng = np.random.default_rng(123)
    book = OrderBook(tick_size=0.01)
    live_ids: list[int] = []
    filled_by_order: dict[int, int] = {}

    for t in range(500):
        action = rng.choice(["limit", "market", "cancel"], p=[0.65, 0.2, 0.15])
        if action == "limit":
            side = "BUY" if rng.random() < 0.5 else "SELL"
            price = round(100.0 + int(rng.integers(-10, 11)) * 0.01, 2)
            qty = int(rng.integers(1, 12))
            order, fills = book.add_limit_order(f"tr_{t % 5}", side, price, qty, timestamp=t)
            if order.remaining > 0:
                live_ids.append(order.order_id)
            for f in fills:
                filled_by_order[f.maker_order_id] = filled_by_order.get(f.maker_order_id, 0) + f.qty
                filled_by_order[f.taker_order_id] = filled_by_order.get(f.taker_order_id, 0) + f.qty
        elif action == "market":
            side = "BUY" if rng.random() < 0.5 else "SELL"
            qty = int(rng.integers(1, 10))
            _, fills = book.add_market_order(f"tr_{t % 5}", side, qty, timestamp=t)
            for f in fills:
                filled_by_order[f.maker_order_id] = filled_by_order.get(f.maker_order_id, 0) + f.qty
                filled_by_order[f.taker_order_id] = filled_by_order.get(f.taker_order_id, 0) + f.qty
        elif live_ids:
            idx = int(rng.integers(0, len(live_ids)))
            oid = live_ids.pop(idx)
            book.cancel_order(oid)

        bid = book.best_bid()
        ask = book.best_ask()
        if bid is not None and ask is not None:
            assert bid < ask

        assert book.total_submitted_qty == (
            2 * book.total_filled_qty + book.total_cancelled_qty + book.total_resting_qty()
        )
        for o, _ in book._orders.values():
            assert o.remaining > 0
            assert o.remaining <= o.qty
            assert filled_by_order.get(o.order_id, 0) + o.remaining == o.qty


def test_invalid_inputs_rejected():
    book = OrderBook(tick_size=0.01)
    with pytest.raises(ValueError):
        book.add_limit_order("t", "HOLD", 100.0, 1)
    with pytest.raises(ValueError):
        book.add_limit_order("t", "BUY", 100.0, 0)
    with pytest.raises(ValueError):
        book.add_limit_order("t", "BUY", -1.0, 1)
    with pytest.raises(ValueError):
        book.add_limit_order("t", "BUY", float("nan"), 1)
