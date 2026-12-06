# Adversarial Market-Making Agent

Automated market-making agent with Avellaneda-Stoikov inventory quoting, toxicity defense, a hard risk layer, and a deterministic limit-order-book simulator.

## Run

```
make run
```

## Test

```
make test
```

## Architecture

The simulator (`src/simulator.py`) steps a discrete-time market backed by a price-time priority limit order book (`src/book.py`) and an `Exchange` adapter (`src/adapter.py`). Exogenous noise, momentum, and lookahead-informed traders (`src/traders.py`) interact with the book while `MarketMakerAgent` (`src/strategy.py`) computes fair value (mid, microprice, and smoothed signed trade flow), skews quotes via an Avellaneda-Stoikov reservation price, and scales or pulls quotes using a decaying toxicity score. Every agent order passes through `RiskManager` (`src/risk.py`), which enforces size, inventory, open-order, self-trade, and drawdown kill-switch limits before reaching the exchange. `src/metrics.py` and `src/run_demo.py` benchmark the agent against fixed-spread and inventory-skew baselines across five scenarios and write `results/results.md` and `results/results.png`.

## Benchmark Notes

- In `calm`, `FixedMM` posts a slightly higher raw PnL (`32.16` vs `29.40`) because it holds large unhedged inventory (`Mean|Inv| = 20.61` vs `4.24`), which adds directional variance: `Agent` achieves more than double the per-step Sharpe (`0.6351` vs `0.2939`) with `7x` lower max drawdown (`0.55` vs `4.01`).
- In `one_sided`, `SkewMM` (`+0.88`) outperforms `Agent` (`-8.67`) because `SkewMM` applies a stronger linear inventory skew (`0.002` per share) than `Agent`'s low-variance `gamma * var_est` skew (`~0.00156`), and `Agent` pauses quoting during high-toxicity bursts instead of continuously trading out of drift inventory.

## Folder Map

```
yubi-challenge-3/
  README.md
  SUBMISSION.md
  Dockerfile
  Makefile
  requirements.txt
  src/
    book.py
    simulator.py
    traders.py
    strategy.py
    risk.py
    adapter.py
    metrics.py
    run_demo.py
  tests/
    test_book.py
    test_risk.py
    test_strategy.py
    test_invariants.py
    test_determinism.py
```
