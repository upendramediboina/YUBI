# Problem 3 - Adversarial Market-Making Agent

**Candidate Name:** MEDIBOINA NAGA UPENDRA PULLAIAH SWAMY
**Institution & Roll Identifier:** VIT-AP University | 23BCE8246
**GitHub Repository Link:** https://github.com/upendramediboina/YUBI.git
**Target Commit Hash:** 45822fc90da3a000589911fde2bdbfede9eca102

## 1. Problem Definition

A market maker earns the bid-ask spread from two-way flow but loses to adverse selection when informed traders pick off stale quotes ahead of price moves, and to inventory risk under one-sided flow. The task is to build an automated quoting agent that controls inventory, adapts spreads and sizes to toxic flow, enforces hard risk limits independently of strategy logic, and runs reproducibly in a deterministic simulator and exchange adapter.

## 2. Solution Approach with Usecase

Running `make run` benchmarks the agent against two baselines (`FixedSpreadMM` and `InventorySkewMM`) across five regimes (`calm`, `high_vol`, `heavy_informed`, `flash_jump`, `one_sided`) over 10 seeds. Each step, the agent reads a `BookSnapshot`, updates fair value and toxicity estimates, computes quotes, and submits orders through `RiskManager` to `SimExchange`. Supporting a tournament API only requires implementing `LiveExchange`.

Trade-offs:
- **Order-flow nudge**: Blending trade imbalance into fair value helps against informed bursts but reduces quoting aggressiveness in persistent one-sided drift.
- **Veto-only risk**: `RiskManager` rejects limit-breaching orders rather than clipping them, keeping strategy bugs visible while guaranteeing hard bounds.
- **Isolated runs**: Each market maker runs on identical seeded paths so strategies do not steal fills from each other.

## 3. User Interface Design

CLI-only (`python -m src.run_demo`): prints a scenario table to stdout and writes `results/results.md` and a four-panel chart in `results/results.png`.

## 4. System Architecture & Technical Approach

- **Order Book (`src/book.py`)**: Integer-tick price dictionaries paired with `bisect`-sorted tick lists and FIFO `deque` queues give O(1) best-bid/ask matching, O(1) cancel lookup, and exact tick precision.
- **Fair Value (`src/strategy.py`)**: Blends mid and opposite-size-weighted microprice (`w_mid=0.55`, `w_micro=0.45`), nudged by a trade-flow EMA (`w_flow=0.30`).
- **Avellaneda-Stoikov Quoting**: Reservation price `r = fv - q * gamma * var_est` (`gamma=2.5`, EMA variance floored at `min_vol^2`). Half-spread `h = max(min_half, vol_spread_mult * sigma + 0.5 * gamma * var_est) + tox_spread_mult * max(0, tox - tox_widen_threshold) * max(tick, sigma)`, rounded outward with `bid < ask`.
- **Toxicity Score**: Combines rolling order-flow imbalance (`N=20`), negative 4-tick markout, and one-sided fill streaks; decays (`0.85`/tick) when flow normalizes. High scores widen spreads, cut size, and pull quotes for a short cooldown.

## 5. Invariants, Concurrency & Edge Conditions

`RiskManager` sits between `MarketMakerAgent` and `Exchange`, enforcing max inventory (including open same-side orders), max order size, max open orders per side, `bid < ask`, no self-trade, and a drawdown kill switch that cancels quotes and flattens inventory. Empty/one-sided books, wide spreads, zero initial volatility, jumps, partial fills, rapid fill bursts, and stale cancels are verified by 64 tests (`make test`), including per-step invariants over 25 simulations and 15 random chaotic sequences.

## 6. Empirical Benchmarks & Performance Metrics

Environment: 800 steps/run, `tick_size=0.01`, `initial_price=100.0`, seeds `101..110`, 0-tick MM latency, 4-tick informed lookahead, unannualized per-step Sharpe:

- **calm**: Agent PnL `29.40` (Sharpe `0.6351`, MaxDD `0.55`, Mean|Inv| `4.24`) vs FixedMM `32.16` (`0.2939`, `4.01`, `20.61`) and SkewMM `27.97` (`0.6133`, `0.48`, `2.52`).
- **high_vol**: Agent `-18.46` (MaxDD `27.74`) vs FixedMM `-72.57` (`82.36`) and SkewMM `-45.94` (`53.10`).
- **heavy_informed**: Agent `7.35` (MaxDD `7.60`) vs FixedMM `-26.92` (`42.63`) and SkewMM `6.29` (`9.52`).
- **flash_jump**: Agent `-57.48` (MaxDD `78.64`) vs FixedMM `-145.29` (`155.10`) and SkewMM `-117.66` (`125.14`).
- **one_sided**: Agent `-8.67` (MaxDD `15.78`) vs FixedMM `-86.24` (`88.67`) and SkewMM `0.88` (`7.43`).

## 7. Trade-Off Analysis & Scalability Limits

At 10x event rate, Python `bisect` level updates, O(L) `deque.remove` cancels, and `get_fills` full-list scans become bottlenecks. Moving the book to C++/Rust, using doubly-linked order nodes or lazy tombstones, indexing fills by cursor, and sharding by instrument resolves this.

## 8. AI Assistance Audit Log

Real mistakes, wrong assumptions, and bugs encountered during the build, with diagnosis and fixes (from `AI_NOTES.md`):

1. **Order book quantity conservation formula (`tests/test_book.py`)**: Initially wrote `total_submitted_qty == total_filled_qty + total_cancelled_qty + total_resting_qty()`. Running `test_no_crossed_book_and_quantity_conservation` failed with a gap equal to `total_filled_qty` because every matched unit consumes 1 unit from the maker order and 1 unit from the taker order. Fixed the invariant to `2 * total_filled_qty + total_cancelled_qty + total_resting_qty()`.
2. **Avellaneda-Stoikov risk aversion `gamma` scale (`src/strategy.py`)**: Initially set `gamma = 0.06`. Because `min_vol = 0.02` gives `var_est = 0.0004`, `q * gamma * var_est` was `< 0.001` even at `q = 15`, producing sub-tick skew that rounded away to zero (`test_inventory_skew_and_limit_behavior` caught `ask_long == ask_0`). Raised default `gamma` to `2.5` so inventory skew moves quotes by ~1-2 ticks at moderate inventory in low-vol regimes.
3. **One-sided scenario starving passive ask liquidity (`src/traders.py`)**: Initially `NoiseTrader` applied `buy_prob` to both resting limit orders and aggressive market orders. In `one_sided` (`buy_prob=0.78`), this starved the ask side of the book, causing `mid` to drift +7% above fundamental and preventing immediate kill-switch market-order flattening (`halted` at t=77 while remaining short 12 until t=189). Fixed `NoiseTrader` so passive limit liquidity rests symmetrically (50/50) while `buy_prob` governs aggressive market order flow.
