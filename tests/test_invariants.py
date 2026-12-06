import math
import numpy as np
import pytest

from src.adapter import OrderRequest, SimExchange
from src.risk import RiskConfig, RiskManager
from src.simulator import SCENARIOS, ScenarioConfig, run_simulation
from src.strategy import MarketMakerAgent, StrategyConfig


def _assert_step_invariants(
    exchange: SimExchange,
    agent: MarketMakerAgent,
    risk: RiskManager,
    seen_trade_ids: set[int],
    order_filled_qty: dict[int, int],
    order_initial_qty: dict[int, int],
) -> None:
    book = exchange.book
    acct = exchange.get_account(agent.trader_id)
    mark = exchange.mark_price()

    # 1. Risk limits never breached.
    assert abs(acct.inventory) <= risk.config.max_inventory
    open_buys = [o for o in acct.open_orders if o.side == "BUY"]
    open_sells = [o for o in acct.open_orders if o.side == "SELL"]
    assert len(open_buys) <= risk.config.max_open_orders_per_side
    assert len(open_sells) <= risk.config.max_open_orders_per_side
    for o in acct.open_orders:
        assert 0 < o.remaining <= risk.config.max_order_size

    # 2. Accounting identity: cash + inventory * mark == total_pnl == realized + unrealized.
    assert math.isclose(acct.cash + acct.inventory * mark, acct.total_pnl, abs_tol=1e-7)
    assert math.isclose(acct.realized_pnl + acct.unrealized_pnl, acct.total_pnl, abs_tol=1e-7)

    # 3. Quote sanity whenever quotes are posted.
    bid, ask = agent.last_quotes
    if bid is not None and ask is not None:
        assert bid > 0
        assert bid < ask

    # 4. Kill switch halt enforcement: no open quotes once halted.
    if risk.halted:
        assert acct.open_orders == []

    # 5. Order book integrity: not crossed, no negative quantities, exact conservation.
    best_bid = book.best_bid()
    best_ask = book.best_ask()
    if best_bid is not None and best_ask is not None:
        assert best_bid < best_ask

    assert book.total_submitted_qty == (
        2 * book.total_filled_qty + book.total_cancelled_qty + book.total_resting_qty()
    )
    for order, _ in book._orders.values():
        assert order.remaining > 0
        assert order.remaining <= order.qty
        order_initial_qty.setdefault(order.order_id, order.qty)

    # 6. No order filled twice / no trade ID duplicated / no overfill.
    for fill in exchange.get_fills(agent.trader_id):
        if fill.trade_id not in seen_trade_ids:
            seen_trade_ids.add(fill.trade_id)
            assert fill.qty > 0
            order_filled_qty[fill.maker_order_id] = order_filled_qty.get(fill.maker_order_id, 0) + fill.qty
            order_filled_qty[fill.taker_order_id] = order_filled_qty.get(fill.taker_order_id, 0) + fill.qty
            if fill.maker_order_id in order_initial_qty:
                assert order_filled_qty[fill.maker_order_id] <= order_initial_qty[fill.maker_order_id]


@pytest.mark.parametrize("scenario_name", list(SCENARIOS.keys()))
@pytest.mark.parametrize("seed", [11, 22, 33, 44, 55])
def test_full_simulation_invariants_across_scenarios_and_seeds(scenario_name: str, seed: int):
    base = SCENARIOS[scenario_name]
    scen = ScenarioConfig(
        name=base.name,
        n_steps=300,
        tick_size=base.tick_size,
        initial_price=base.initial_price,
        fundamental_vol=base.fundamental_vol,
        fundamental_drift=base.fundamental_drift,
        jump_prob=base.jump_prob,
        jump_size=base.jump_size,
        lookahead_ticks=base.lookahead_ticks,
        informed_prob=base.informed_prob,
        informed_edge_ticks=base.informed_edge_ticks,
        momentum_prob=base.momentum_prob,
        noise_buy_prob=base.noise_buy_prob,
    )

    seen_trade_ids: set[int] = set()
    order_filled_qty: dict[int, int] = {}
    order_initial_qty: dict[int, int] = {}
    state: dict[str, RiskManager] = {}

    def make_agent(ex: SimExchange) -> MarketMakerAgent:
        rm = RiskManager(ex, "agent", RiskConfig(max_inventory=40, max_order_size=10, max_drawdown=80.0))
        state["risk"] = rm
        return MarketMakerAgent(rm, StrategyConfig())

    def hook(t: int, ex: SimExchange, ag: object) -> None:
        assert isinstance(ag, MarketMakerAgent)
        _assert_step_invariants(ex, ag, state["risk"], seen_trade_ids, order_filled_qty, order_initial_qty)

    res = run_simulation(scen, seed, make_agent, step_invariant_hook=hook)
    assert len(res.pnls) == 300


def test_kill_switch_triggers_and_halts_in_simulation():
    scen = ScenarioConfig(
        name="adversarial_dd",
        n_steps=400,
        fundamental_vol=0.08,
        jump_prob=0.04,
        jump_size=0.80,
        informed_prob=0.60,
        momentum_prob=0.25,
    )
    risk_cfg = RiskConfig(max_inventory=30, max_order_size=8, max_drawdown=15.0)
    halted_seen = False

    for seed in range(1, 8):
        holder: dict[str, RiskManager] = {}
        halted_at: list[int] = []

        def make_agent(ex: SimExchange) -> MarketMakerAgent:
            rm = RiskManager(ex, "agent", risk_cfg)
            holder["risk"] = rm
            return MarketMakerAgent(rm, StrategyConfig())

        def hook(t: int, ex: SimExchange, ag: object) -> None:
            rm = holder["risk"]
            acct = ex.get_account("agent")
            if rm.halted:
                halted_at.append(t)
                assert acct.open_orders == []
                assert acct.halted is True

        res = run_simulation(scen, seed, make_agent, step_invariant_hook=hook)
        if halted_at:
            halted_seen = True
            first_halt = halted_at[0]
            assert all(res.halted[i] for i in range(first_halt, len(res.halted)))
            # Once flattened after halt, inventory stays zero.
            if res.inventories[first_halt] == 0:
                assert all(res.inventories[i] == 0 for i in range(first_halt, len(res.inventories)))

    assert halted_seen


def test_adversarial_omniscient_opponent_never_breaches_risk_limits():
    scen = ScenarioConfig(
        name="omniscient",
        n_steps=400,
        fundamental_vol=0.06,
        jump_prob=0.03,
        jump_size=0.60,
        lookahead_ticks=1,
        informed_prob=1.0,
        informed_edge_ticks=0.5,
        momentum_prob=0.3,
    )
    risk_cfg = RiskConfig(max_inventory=25, max_order_size=6, max_drawdown=40.0)
    for seed in [7, 13, 19]:
        holder: dict[str, RiskManager] = {}

        def make_agent(ex: SimExchange) -> MarketMakerAgent:
            rm = RiskManager(ex, "agent", risk_cfg)
            holder["risk"] = rm
            return MarketMakerAgent(rm)

        def hook(t: int, ex: SimExchange, ag: object) -> None:
            acct = ex.get_account("agent")
            assert abs(acct.inventory) <= risk_cfg.max_inventory
            assert math.isclose(acct.cash + acct.inventory * ex.mark_price(), acct.total_pnl, abs_tol=1e-7)

        run_simulation(scen, seed, make_agent, step_invariant_hook=hook)


@pytest.mark.parametrize("seed", list(range(1, 16)))
def test_property_random_chaotic_event_sequences(seed: int):
    rng = np.random.default_rng(seed)
    ex = SimExchange(tick_size=0.01, initial_price=100.0)
    rm = RiskManager(ex, "agent", RiskConfig(max_inventory=20, max_order_size=5, max_drawdown=50.0))
    agent = MarketMakerAgent(rm, StrategyConfig(base_order_size=4))

    seen_trade_ids: set[int] = set()
    order_filled_qty: dict[int, int] = {}
    order_initial_qty: dict[int, int] = {}
    other_orders: list[tuple[str, int]] = []
    ref_price = 100.0

    for t in range(200):
        ex.advance_time(t)
        agent.on_step()

        event = rng.choice(["normal", "sweep", "wipe_side", "empty_book", "jump", "stale_cancel"])
        if event == "jump":
            ref_price = max(10.0, ref_price + float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.2, 1.2)))
        elif event == "empty_book":
            for tid, oid in other_orders:
                ex.cancel_order(tid, oid)
            other_orders.clear()
        elif event == "wipe_side":
            side = "BUY" if rng.random() < 0.5 else "SELL"
            ex.submit_order("sweeper", OrderRequest(side=side, qty=25, order_type="MARKET"))
        elif event == "sweep":
            side = "BUY" if rng.random() < 0.5 else "SELL"
            for _ in range(int(rng.integers(2, 6))):
                ex.submit_order("sweeper", OrderRequest(side=side, qty=int(rng.integers(1, 6)), order_type="MARKET"))
        elif event == "stale_cancel":
            # Cancel already-filled or random order IDs; must never crash.
            ex.cancel_order("agent", int(rng.integers(1, 500)))
            if other_orders:
                tid, oid = other_orders.pop(0)
                ex.cancel_order(tid, oid)
        else:
            for _ in range(int(rng.integers(1, 4))):
                side = "BUY" if rng.random() < 0.5 else "SELL"
                offset = int(rng.integers(1, 15)) * 0.01
                px = round(max(1.0, ref_price + (-offset if side == "BUY" else offset)), 2)
                o = ex.submit_order("crowd", OrderRequest(side=side, qty=int(rng.integers(1, 8)), price=px))
                if o is not None and o.remaining > 0:
                    other_orders.append(("crowd", o.order_id))

        ex.update_marks()
        _assert_step_invariants(ex, agent, rm, seen_trade_ids, order_filled_qty, order_initial_qty)
