from src.adapter import OrderRequest, SimExchange
from src.risk import RiskConfig, RiskManager
from src.strategy import MarketMakerAgent, StrategyConfig


def _seed_book(ex: SimExchange, bid: float = 99.98, ask: float = 100.02, qty: int = 10) -> None:
    ex.submit_order("liq", OrderRequest("BUY", qty, bid))
    ex.submit_order("liq", OrderRequest("SELL", qty, ask))


def test_inventory_skew_and_limit_behavior():
    ex = SimExchange()
    _seed_book(ex)
    rm = RiskManager(ex, "agent", RiskConfig(max_inventory=20, max_order_size=5))
    agent = MarketMakerAgent(rm, StrategyConfig(base_order_size=5))

    snap = rm.get_snapshot()
    bid_0, ask_0, bsz_0, ssz_0 = agent.compute_quotes(snap, inventory=0)
    bid_long, ask_long, bsz_long, ssz_long = agent.compute_quotes(snap, inventory=15)
    bid_short, ask_short, bsz_short, ssz_short = agent.compute_quotes(snap, inventory=-15)

    assert bid_0 is not None and ask_0 is not None
    assert bid_long is not None and ask_long is not None
    assert bid_short is not None and ask_short is not None
    # Positive inventory shifts quotes down; negative shifts quotes up.
    assert bid_long < bid_0 and ask_long < ask_0
    assert bid_short > bid_0 and ask_short > ask_0
    assert bsz_long < bsz_0
    assert ssz_short < ssz_0

    # At max inventory, quote only the reducing side.
    _, _, bsz_max, ssz_max = agent.compute_quotes(snap, inventory=20)
    assert bsz_max == 0 and ssz_max > 0
    _, _, bsz_min, ssz_min = agent.compute_quotes(snap, inventory=-20)
    assert ssz_min == 0 and bsz_min > 0


def test_toxicity_widens_pulls_and_recovers():
    ex = SimExchange()
    _seed_book(ex, bid=99.98, ask=100.02, qty=10)
    cfg = StrategyConfig(
        tox_widen_threshold=0.20,
        tox_pull_threshold=0.75,
        pull_cooldown_ticks=2,
        tox_decay=0.65,
        markout_horizon_k=2,
    )
    rm = RiskManager(ex, "agent", RiskConfig(max_inventory=40, max_order_size=5))
    agent = MarketMakerAgent(rm, cfg)

    # Baseline calm spread.
    agent.on_step()
    b0, a0 = agent.last_quotes
    assert b0 is not None and a0 is not None and b0 < a0
    calm_spread = a0 - b0

    # Simulate one-sided toxic buying hitting our ask, followed by upward price jump.
    for t in range(1, 7):
        ex.advance_time(t)
        agent.on_step()
        # Aggressive buyer sweeps our ask and pushes mid up.
        ex.submit_order("toxic", OrderRequest("BUY", 5, order_type="MARKET"))
        ex.submit_order("liq", OrderRequest("BUY", 10, round(99.98 + t * 0.06, 2)))
        ex.submit_order("liq", OrderRequest("SELL", 10, round(100.02 + t * 0.06, 2)))

    # Agent toxicity score should elevate and either widen spread or pull quotes.
    assert agent.toxicity_score > cfg.tox_widen_threshold
    saw_wider_or_pulled = False
    for t in range(7, 10):
        ex.advance_time(t)
        agent.on_step()
        b, a = agent.last_quotes
        if b is None or a is None or (a - b) > calm_spread + 1e-6:
            saw_wider_or_pulled = True
    assert saw_wider_or_pulled

    # Normalize with balanced quiet ticks; toxicity decays and quotes resume.
    for t in range(10, 45):
        ex.advance_time(t)
        side = "BUY" if t % 2 == 0 else "SELL"
        ex.submit_order("noise", OrderRequest(side, 1, order_type="MARKET"))
        agent.on_step()

    assert agent.toxicity_score < cfg.tox_widen_threshold
    b_rec, a_rec = agent.last_quotes
    assert b_rec is not None and a_rec is not None and b_rec < a_rec


def test_empty_and_one_sided_book_edge_cases():
    ex = SimExchange()
    rm = RiskManager(ex, "agent", RiskConfig())
    agent = MarketMakerAgent(rm)

    # Completely empty book.
    agent.on_step()
    b, a = agent.last_quotes
    assert b is not None and a is not None and b < a

    # One-sided book (asks only).
    ex.cancel_all("agent")
    ex.submit_order("liq", OrderRequest("SELL", 5, 101.00))
    ex.advance_time(1)
    agent.on_step()
    b1, a1 = agent.last_quotes
    assert b1 is not None and a1 is not None and b1 < a1


def test_wide_spread_zero_vol_price_jump_and_rapid_fills():
    ex = SimExchange()
    _seed_book(ex, bid=98.00, ask=102.00, qty=5)
    rm = RiskManager(ex, "agent", RiskConfig(max_inventory=30, max_order_size=5))
    agent = MarketMakerAgent(rm, StrategyConfig(min_vol=0.02))

    # Zero realized volatility for 15 ticks on a wide spread must stay quoted with bid < ask.
    for t in range(15):
        ex.advance_time(t)
        agent.on_step()
        b, a = agent.last_quotes
        assert b is not None and a is not None and b < a

    calm_spread = agent.last_quotes[1] - agent.last_quotes[0]

    # Sudden jump + rapid sequence of fills in one tick.
    ex.advance_time(15)
    ex.submit_order("jumper", OrderRequest("BUY", 5, 102.00))
    ex.submit_order("jumper", OrderRequest("BUY", 5, 102.00))
    ex.submit_order("liq", OrderRequest("BUY", 5, 101.80))
    ex.submit_order("liq", OrderRequest("SELL", 5, 102.20))
    agent.on_step()
    b2, a2 = agent.last_quotes
    assert b2 is None or a2 is None or (a2 - b2) >= calm_spread

