from dataclasses import dataclass
import numpy as np

from src.simulator import SimulationResult


@dataclass
class RunMetrics:
    total_pnl: float
    sharpe: float
    max_drawdown: float
    fill_rate: float
    avg_spread_captured: float
    adverse_selection_cost: float
    mean_abs_inventory: float
    max_abs_inventory: int


def compute_metrics(result: SimulationResult, markout_horizon: int = 4) -> RunMetrics:
    pnls = np.asarray(result.pnls, dtype=float)
    total_pnl = float(pnls[-1]) if len(pnls) > 0 else 0.0

    # Per-step (unannualized) Sharpe ratio of PnL changes.
    diffs = np.diff(np.concatenate(([0.0], pnls)))
    std = float(np.std(diffs))
    sharpe = float(np.mean(diffs) / std) if std > 1e-12 else 0.0

    max_drawdown = float(max(result.drawdowns)) if result.drawdowns else 0.0

    filled_qty = sum(f.qty for f in result.fills)
    fill_rate = (filled_qty / result.submitted_qty) if result.submitted_qty > 0 else 0.0

    spread_num = 0.0
    adv_num = 0.0
    adv_den = 0
    n_steps = len(result.mark_prices)

    for f in result.fills:
        d = 1.0 if f.side == "BUY" else -1.0
        spread_num += f.qty * d * (f.mid_at_fill - f.price)

        if f.timestamp + markout_horizon < n_steps:
            future_mid = result.mark_prices[f.timestamp + markout_horizon]
            markout = d * (future_mid - f.price)
            adv_num += f.qty * max(0.0, -markout)
            adv_den += f.qty

    avg_spread_captured = (spread_num / filled_qty) if filled_qty > 0 else 0.0
    adverse_selection_cost = (adv_num / adv_den) if adv_den > 0 else 0.0

    inv = np.abs(np.asarray(result.inventories, dtype=float))
    mean_abs_inv = float(np.mean(inv)) if len(inv) > 0 else 0.0
    max_abs_inv = int(np.max(inv)) if len(inv) > 0 else 0

    return RunMetrics(
        total_pnl=total_pnl,
        sharpe=sharpe,
        max_drawdown=max_drawdown,
        fill_rate=fill_rate,
        avg_spread_captured=avg_spread_captured,
        adverse_selection_cost=adverse_selection_cost,
        mean_abs_inventory=mean_abs_inv,
        max_abs_inventory=max_abs_inv,
    )


def aggregate_metrics(runs: list[RunMetrics]) -> RunMetrics:
    n = max(1, len(runs))
    return RunMetrics(
        total_pnl=sum(r.total_pnl for r in runs) / n,
        sharpe=sum(r.sharpe for r in runs) / n,
        max_drawdown=sum(r.max_drawdown for r in runs) / n,
        fill_rate=sum(r.fill_rate for r in runs) / n,
        avg_spread_captured=sum(r.avg_spread_captured for r in runs) / n,
        adverse_selection_cost=sum(r.adverse_selection_cost for r in runs) / n,
        mean_abs_inventory=sum(r.mean_abs_inventory for r in runs) / n,
        max_abs_inventory=round(sum(r.max_abs_inventory for r in runs) / n),
    )
