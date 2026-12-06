import os
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.metrics import RunMetrics, aggregate_metrics, compute_metrics
from src.risk import RiskConfig, RiskManager
from src.simulator import SCENARIOS, run_simulation
from src.strategy import MarketMakerAgent, StrategyConfig
from src.traders import FixedSpreadMM, InventorySkewMM


SEEDS = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]


def make_agent(exchange):
    risk = RiskManager(exchange, "agent", RiskConfig())
    return MarketMakerAgent(risk, StrategyConfig())


def make_fixed(exchange):
    return FixedSpreadMM(exchange, trader_id="fixed_mm", max_inventory=40)


def make_skew(exchange):
    return InventorySkewMM(exchange, trader_id="skew_mm", max_inventory=40)


def run_benchmarks() -> dict[str, dict[str, RunMetrics]]:
    agents = [
        ("Agent", make_agent),
        ("FixedMM", make_fixed),
        ("SkewMM", make_skew),
    ]
    summary: dict[str, dict[str, RunMetrics]] = {}
    for scen_name, scen_cfg in SCENARIOS.items():
        summary[scen_name] = {}
        for label, factory in agents:
            runs = [
                compute_metrics(run_simulation(scen_cfg, seed, factory))
                for seed in SEEDS
            ]
            summary[scen_name][label] = aggregate_metrics(runs)
    return summary


def format_table(summary: dict[str, dict[str, RunMetrics]]) -> str:
    header = (
        "| Scenario       | Strategy |   PnL   | Sharpe  | MaxDD  | FillRate | SpreadCap | AdvCost | Mean|Inv| | Max|Inv| |"
    )
    sep = (
        "|----------------|----------|---------|---------|--------|----------|-----------|---------|-----------|----------|"
    )
    lines = [header, sep]
    for scen_name, by_agent in summary.items():
        for label, m in by_agent.items():
            lines.append(
                f"| {scen_name:<14} | {label:<8} | {m.total_pnl:7.2f} | {m.sharpe:7.4f} | "
                f"{m.max_drawdown:6.2f} | {m.fill_rate:8.3f} | {m.avg_spread_captured:9.4f} | "
                f"{m.adverse_selection_cost:7.4f} | {m.mean_abs_inventory:9.2f} | {m.max_abs_inventory:8d} |"
            )
    return "\n".join(lines)


def save_results_markdown(summary: dict[str, dict[str, RunMetrics]], path: str) -> None:
    sample_scen = next(iter(SCENARIOS.values()))
    table = format_table(summary)
    content = (
        "# Benchmark Results\n\n"
        "## Environment Parameters\n\n"
        f"- Steps per run: {sample_scen.n_steps}\n"
        f"- Tick size: {sample_scen.tick_size}\n"
        f"- Initial price: {sample_scen.initial_price}\n"
        f"- Seeds ({len(SEEDS)}): {SEEDS}\n"
        f"- Informed lookahead: {sample_scen.lookahead_ticks} ticks\n"
        "- Latency assumption: 0-tick quote update at the start of each discrete step; "
        "informed traders observe the latent fundamental 4 ticks ahead.\n"
        "- Sharpe ratio: unannualized per-step PnL return Sharpe (`mean(dPnL) / std(dPnL)`).\n"
        "- Fill rate: `filled_qty / submitted_qty`.\n"
        "- SpreadCap: quantity-weighted average `side_sign * (mid_at_fill - fill_price)`.\n"
        "- AdvCost: quantity-weighted average `max(0, -markout)` at a 4-tick horizon.\n\n"
        "## Scenario Averages\n\n"
        f"{table}\n"
    )
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)


def save_plot(summary: dict[str, dict[str, RunMetrics]], path: str) -> None:
    scenarios = list(summary.keys())
    labels = ["Agent", "FixedMM", "SkewMM"]
    colors = ["#1f77b4", "#7f7f7f", "#ff7f0e"]

    x = np.arange(len(scenarios))
    width = 0.25

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    panels = [
        (axes[0, 0], "total_pnl", "Mean Total PnL"),
        (axes[0, 1], "sharpe", "Per-Step Sharpe"),
        (axes[1, 0], "max_drawdown", "Mean Max Drawdown"),
        (axes[1, 1], "mean_abs_inventory", "Mean |Inventory|"),
    ]

    for ax, attr, title in panels:
        for idx, (label, color) in enumerate(zip(labels, colors)):
            vals = [getattr(summary[s][label], attr) for s in scenarios]
            ax.bar(x + (idx - 1) * width, vals, width, label=label, color=color)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(scenarios, rotation=15)
        ax.axhline(0.0, color="black", linewidth=0.7, linestyle="--")
        ax.grid(axis="y", alpha=0.3)

    axes[0, 0].legend(loc="best")
    fig.suptitle("Adversarial Market-Making Benchmarks (10-Seed Averages)", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    os.makedirs("results", exist_ok=True)
    summary = run_benchmarks()
    table = format_table(summary)
    save_results_markdown(summary, os.path.join("results", "results.md"))
    save_plot(summary, os.path.join("results", "results.png"))
    elapsed = time.perf_counter() - t0

    print("Adversarial Market-Making Benchmark (10 seeds x 800 steps, tick=0.01)")
    print(table)
    print(f"\nSaved results/results.md and results/results.png in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
