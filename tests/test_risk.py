from src.adapter import OrderRequest, SimExchange
from src.risk import RiskConfig, RiskManager


def test_max_order_size_veto():
    ex = SimExchange()
    rm = RiskManager(ex, "agent", RiskConfig(max_order_size=5))
    assert rm.submit_order(OrderRequest("BUY", 6, 99.95)) is None
    assert rm.last_veto_reason == "max_order_size"
    assert rm.submit_order(OrderRequest("BUY", 0, 99.95)) is None
    assert rm.submit_order(OrderRequest("BUY", 5, 99.95)) is not None


def test_max_inventory_including_open_orders():
    ex = SimExchange()
    rm = RiskManager(ex, "agent", RiskConfig(max_inventory=10, max_order_size=6, max_open_orders_per_side=3))
    o1 = rm.submit_order(OrderRequest("BUY", 6, 99.90))
    assert o1 is not None
    # Open buy of 6 + new buy of 5 = 11 > 10, must veto.
    assert rm.submit_order(OrderRequest("BUY", 5, 99.89)) is None
    assert rm.last_veto_reason == "max_inventory"
    # Open buy of 6 + new buy of 4 = 10 <= 10, allowed.
    assert rm.submit_order(OrderRequest("BUY", 4, 99.89)) is not None


def test_max_open_orders_per_side():
    ex = SimExchange()
    rm = RiskManager(ex, "agent", RiskConfig(max_inventory=50, max_order_size=5, max_open_orders_per_side=2))
    assert rm.submit_order(OrderRequest("SELL", 2, 100.05)) is not None
    assert rm.submit_order(OrderRequest("SELL", 2, 100.06)) is not None
    assert rm.submit_order(OrderRequest("SELL", 2, 100.07)) is None
    assert rm.last_veto_reason == "max_open_orders"


def test_crossed_quotes_and_self_trade_vetoed():
    ex = SimExchange()
    rm = RiskManager(ex, "agent", RiskConfig())
    assert rm.submit_quotes(OrderRequest("BUY", 2, 100.05), OrderRequest("SELL", 2, 100.05)) == []
    assert rm.last_veto_reason == "crossed_quotes"
    assert rm.submit_quotes(OrderRequest("BUY", 2, 100.06), OrderRequest("SELL", 2, 100.05)) == []
    assert rm.last_veto_reason == "crossed_quotes"

    assert rm.submit_order(OrderRequest("SELL", 2, 100.05)) is not None
    # New BUY crossing own resting SELL must be vetoed.
    assert rm.submit_order(OrderRequest("BUY", 2, 100.05)) is None
    assert rm.last_veto_reason == "self_trade"
    assert rm.submit_order(OrderRequest("BUY", 2, 100.06)) is None
    assert rm.last_veto_reason == "self_trade"


def test_drawdown_kill_switch_flattens_and_halts():
    ex = SimExchange()
    # Provide resting liquidity so the agent can buy and later flatten.
    ex.submit_order("liq", OrderRequest("SELL", 5, 100.00))
    ex.submit_order("liq", OrderRequest("BUY", 20, 95.00))

    rm = RiskManager(ex, "agent", RiskConfig(max_inventory=20, max_order_size=10, max_drawdown=10.0))
    rm.submit_order(OrderRequest("BUY", 5, 100.00, order_type="MARKET"))
    rm.submit_order(OrderRequest("BUY", 5, 94.00, order_type="LIMIT"))
    assert rm.get_account().inventory == 5

    # Price drops to 95.00 -> unrealized loss = 5 * (95 - 100) = -25 -> drawdown 25 >= 10.
    ex.submit_order("liq", OrderRequest("SELL", 1, 96.00))
    ex.update_marks()

    assert rm.submit_order(OrderRequest("SELL", 1, 96.50)) is None
    assert rm.halted is True
    acct = rm.get_account()
    assert acct.halted is True
    assert acct.inventory == 0
    assert acct.open_orders == []
    # Subsequent submissions remain blocked.
    assert rm.submit_quotes(OrderRequest("BUY", 1, 95.00), OrderRequest("SELL", 1, 96.00)) == []


def test_strategy_cannot_bypass_risk_layer():
    from src.strategy import MarketMakerAgent, StrategyConfig

    ex = SimExchange()
    rm = RiskManager(ex, "agent", RiskConfig(max_inventory=5, max_order_size=2))
    agent = MarketMakerAgent(rm, StrategyConfig(base_order_size=10))
    assert not hasattr(agent, "exchange")
    agent.on_step()
    for o in ex.book.open_orders_for("agent"):
        assert o.qty <= 2
