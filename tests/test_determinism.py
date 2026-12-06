import pytest

from src.metrics import compute_metrics
from src.risk import RiskConfig, RiskManager
from src.simulator import SCENARIOS, ScenarioConfig, run_simulation
from src.strategy import MarketMakerAgent, StrategyConfig
from src.traders import FixedSpreadMM, InventorySkewMM


@pytest.mark.parametrize("scenario_name", list(SCENARIOS.keys()))
def test_same_seed_identical_results(scenario_name: str):
    base = SCENARIOS[scenario_name]
    scen = ScenarioConfig(
        name=base.name,
        n_steps=250,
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

    factories = [
        lambda ex: MarketMakerAgent(RiskManager(ex, "agent", RiskConfig()), StrategyConfig()),
        lambda ex: FixedSpreadMM(ex),
        lambda ex: InventorySkewMM(ex),
    ]
    for factory in factories:
        r1 = run_simulation(scen, seed=42, agent_factory=factory)
        r2 = run_simulation(scen, seed=42, agent_factory=factory)

        assert r1.fundamentals == r2.fundamentals
        assert r1.mids == r2.mids
        assert r1.mark_prices == r2.mark_prices
        assert r1.inventories == r2.inventories
        assert r1.cashes == r2.cashes
        assert r1.pnls == r2.pnls
        assert r1.drawdowns == r2.drawdowns
        assert r1.halted == r2.halted
        assert r1.submitted_qty == r2.submitted_qty
        assert r1.fills == r2.fills
        assert compute_metrics(r1) == compute_metrics(r2)


def test_different_seeds_produce_different_outcomes():
    scen = ScenarioConfig(name="calm_short", n_steps=200)
    r1 = run_simulation(scen, seed=1, agent_factory=lambda ex: MarketMakerAgent(RiskManager(ex, "agent")))
    r2 = run_simulation(scen, seed=2, agent_factory=lambda ex: MarketMakerAgent(RiskManager(ex, "agent")))

    assert r1.fundamentals != r2.fundamentals
    assert r1.pnls != r2.pnls
