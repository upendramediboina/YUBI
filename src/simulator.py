from dataclasses import dataclass, field
from typing import Callable
import numpy as np

from src.adapter import OrderRequest, SimExchange
from src.book import Fill
from src.traders import InformedTrader, MomentumTrader, NoiseTrader, round_to_tick


@dataclass
class ScenarioConfig:
    name: str
    n_steps: int = 800
    tick_size: float = 0.01
    initial_price: float = 100.0
    fundamental_vol: float = 0.02
    fundamental_drift: float = 0.0
    jump_prob: float = 0.0
    jump_size: float = 0.50
    lookahead_ticks: int = 4
    informed_prob: float = 0.15
    informed_edge_ticks: float = 2.0
    momentum_prob: float = 0.15
    noise_buy_prob: float = 0.50


SCENARIOS: dict[str, ScenarioConfig] = {
    "calm": ScenarioConfig(
        name="calm",
        fundamental_vol=0.015,
        jump_prob=0.0,
        informed_prob=0.06,
        momentum_prob=0.08,
        noise_buy_prob=0.50,
    ),
    "high_vol": ScenarioConfig(
        name="high_vol",
        fundamental_vol=0.06,
        jump_prob=0.01,
        jump_size=0.35,
        informed_prob=0.22,
        momentum_prob=0.22,
        noise_buy_prob=0.50,
    ),
    "heavy_informed": ScenarioConfig(
        name="heavy_informed",
        fundamental_vol=0.035,
        jump_prob=0.005,
        jump_size=0.25,
        informed_prob=0.55,
        momentum_prob=0.15,
        noise_buy_prob=0.50,
    ),
    "flash_jump": ScenarioConfig(
        name="flash_jump",
        fundamental_vol=0.02,
        jump_prob=0.015,
        jump_size=0.75,
        informed_prob=0.35,
        momentum_prob=0.25,
        noise_buy_prob=0.50,
    ),
    "one_sided": ScenarioConfig(
        name="one_sided",
        fundamental_vol=0.025,
        fundamental_drift=0.004,
        jump_prob=0.0,
        informed_prob=0.20,
        momentum_prob=0.20,
        noise_buy_prob=0.78,
    ),
}


@dataclass
class FillRecord:
    timestamp: int
    trade_id: int
    side: str  # "BUY" or "SELL" from the agent's perspective
    price: float
    qty: int
    mid_at_fill: float


@dataclass
class SimulationResult:
    scenario: str
    seed: int
    trader_id: str
    timestamps: list[int] = field(default_factory=list)
    fundamentals: list[float] = field(default_factory=list)
    mids: list[float] = field(default_factory=list)
    mark_prices: list[float] = field(default_factory=list)
    inventories: list[int] = field(default_factory=list)
    cashes: list[float] = field(default_factory=list)
    pnls: list[float] = field(default_factory=list)
    drawdowns: list[float] = field(default_factory=list)
    halted: list[bool] = field(default_factory=list)
    fills: list[FillRecord] = field(default_factory=list)
    submitted_qty: int = 0


def generate_fundamental_path(scenario: ScenarioConfig, rng: np.random.Generator) -> list[float]:
    total_len = scenario.n_steps + scenario.lookahead_ticks + 1
    path = [scenario.initial_price]
    price = scenario.initial_price
    for _ in range(1, total_len):
        shock = scenario.fundamental_drift + scenario.fundamental_vol * float(rng.normal())
        if scenario.jump_prob > 0 and rng.random() < scenario.jump_prob:
            direction = 1.0 if rng.random() < 0.5 else -1.0
            shock += direction * scenario.jump_size
        price = max(scenario.tick_size * 10, price + shock)
        path.append(price)
    return path


def _seed_initial_book(exchange: SimExchange, initial_price: float, tick_size: float) -> None:
    for level in range(1, 5):
        bid = round_to_tick(initial_price - level * tick_size, tick_size)
        ask = round_to_tick(initial_price + level * tick_size, tick_size)
        exchange.submit_order("init_seed", OrderRequest(side="BUY", qty=6, price=bid, order_type="LIMIT"))
        exchange.submit_order("init_seed", OrderRequest(side="SELL", qty=6, price=ask, order_type="LIMIT"))


def run_simulation(
    scenario: ScenarioConfig,
    seed: int,
    agent_factory: Callable[[SimExchange], object],
    step_invariant_hook: Callable[[int, SimExchange, object], None] | None = None,
) -> SimulationResult:
    rng = np.random.default_rng(seed)
    fundamental_path = generate_fundamental_path(scenario, rng)

    exchange = SimExchange(tick_size=scenario.tick_size, initial_price=scenario.initial_price)
    _seed_initial_book(exchange, scenario.initial_price, scenario.tick_size)

    agent = agent_factory(exchange)
    trader_id = getattr(agent, "trader_id")

    noise = NoiseTrader(
        "noise_trader",
        tick_size=scenario.tick_size,
        buy_prob=scenario.noise_buy_prob,
    )
    informed = InformedTrader(
        "informed_trader",
        tick_size=scenario.tick_size,
        arrival_prob=scenario.informed_prob,
        edge_ticks=scenario.informed_edge_ticks,
    )
    momentum = MomentumTrader(
        "momentum_trader",
        tick_size=scenario.tick_size,
        arrival_prob=scenario.momentum_prob,
    )

    result = SimulationResult(scenario=scenario.name, seed=seed, trader_id=trader_id)
    last_trade_id = 0

    for t in range(scenario.n_steps):
        exchange.advance_time(t)
        agent.on_step()

        mid_before_flow = exchange.mark_price()
        future_f = fundamental_path[t + scenario.lookahead_ticks]
        informed.step(exchange, rng, future_f)
        momentum.step(exchange, rng)
        noise.step(exchange, rng, fundamental_path[t])

        exchange.update_marks()
        acct = exchange.get_account(trader_id)
        snap = exchange.get_snapshot()

        new_fills: list[Fill] = exchange.get_fills(trader_id, since_trade_id=last_trade_id)
        for fill in new_fills:
            last_trade_id = max(last_trade_id, fill.trade_id)
            if fill.taker_id == trader_id:
                side = fill.aggressor_side
            else:
                side = "SELL" if fill.aggressor_side == "BUY" else "BUY"
            result.fills.append(
                FillRecord(
                    timestamp=fill.timestamp,
                    trade_id=fill.trade_id,
                    side=side,
                    price=fill.price,
                    qty=fill.qty,
                    mid_at_fill=mid_before_flow,
                )
            )

        result.timestamps.append(t)
        result.fundamentals.append(fundamental_path[t])
        result.mids.append(snap.mid if snap.mid is not None else snap.mark_price)
        result.mark_prices.append(snap.mark_price)
        result.inventories.append(acct.inventory)
        result.cashes.append(acct.cash)
        result.pnls.append(acct.total_pnl)
        result.drawdowns.append(acct.drawdown)
        result.halted.append(acct.halted)

        if step_invariant_hook is not None:
            step_invariant_hook(t, exchange, agent)

    result.submitted_qty = exchange.submitted_qty(trader_id)
    return result
