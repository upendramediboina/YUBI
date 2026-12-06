from collections import deque
from dataclasses import dataclass
import math

from src.adapter import BookSnapshot, OrderRequest
from src.book import Fill
from src.risk import RiskManager


@dataclass
class StrategyConfig:
    tick_size: float = 0.01
    initial_price: float = 100.0

    # Fair value blend weights
    w_mid: float = 0.55
    w_micro: float = 0.45
    w_flow: float = 0.30
    flow_ema_alpha: float = 0.25
    flow_nudge_ticks: float = 2.0

    # Volatility & Avellaneda-Stoikov quoting
    vol_ema_alpha: float = 0.12
    min_vol: float = 0.02
    gamma: float = 2.5
    vol_spread_mult: float = 0.80
    min_half_spread_ticks: int = 2
    base_order_size: int = 5

    # Toxicity scoring & decay
    tox_window_n: int = 20
    markout_horizon_k: int = 4
    markout_memory_ticks: int = 40
    streak_cap: int = 4
    w_tox_ofi: float = 0.40
    w_tox_markout: float = 0.45
    w_tox_streak: float = 0.35
    tox_rise_alpha: float = 0.45
    tox_decay: float = 0.85

    # Toxicity defense thresholds
    tox_widen_threshold: float = 0.25
    tox_spread_mult: float = 3.0
    tox_size_threshold: float = 0.45
    tox_size_reduction: float = 0.85
    tox_pull_threshold: float = 0.90
    pull_cooldown_ticks: int = 3


class MarketMakerAgent:
    def __init__(self, risk: RiskManager, config: StrategyConfig | None = None):
        self.risk = risk
        self.trader_id = risk.trader_id
        self.cfg = config or StrategyConfig()

        self._last_fv: float = self.cfg.initial_price
        self._last_mid: float | None = None
        self._var_est: float = self.cfg.min_vol ** 2
        self._flow_ema: float = 0.0

        self._last_market_trade_id: int = 0
        self._last_agent_trade_id: int = 0

        self._trade_signs: deque[tuple[int, int]] = deque(maxlen=self.cfg.tox_window_n)
        self._pending_markouts: deque[tuple[int, float, int]] = deque()
        self._recent_markouts: deque[tuple[int, float]] = deque(maxlen=25)

        self._last_fill_side: str | None = None
        self._fill_streak: int = 0
        self._ticks_since_fill: int = 0

        self.toxicity_score: float = 0.0
        self.cooldown_remaining: int = 0
        self.last_quotes: tuple[float | None, float | None] = (None, None)

    def _round_down(self, price: float) -> float:
        tick = self.cfg.tick_size
        return round(math.floor(price / tick + 1e-9) * tick, 8)

    def _round_up(self, price: float) -> float:
        tick = self.cfg.tick_size
        return round(math.ceil(price / tick - 1e-9) * tick, 8)

    def _update_market_signals(self, snap: BookSnapshot) -> tuple[float, float, bool]:
        """Update volatility, flow EMA, and fair value from the current snapshot."""
        one_sided_or_empty = snap.best_bid is None or snap.best_ask is None
        ref_mid = snap.mid if snap.mid is not None else snap.mark_price
        if not math.isfinite(ref_mid) or ref_mid <= 0:
            ref_mid = self._last_fv

        if self._last_mid is not None and snap.mid is not None:
            diff = snap.mid - self._last_mid
            self._var_est = (
                (1.0 - self.cfg.vol_ema_alpha) * self._var_est
                + self.cfg.vol_ema_alpha * (diff * diff)
            )
        self._var_est = max(self._var_est, self.cfg.min_vol ** 2)
        if snap.mid is not None:
            self._last_mid = snap.mid

        new_trades = [t for t in snap.recent_trades if t.trade_id > self._last_market_trade_id]
        if new_trades:
            self._last_market_trade_id = max(t.trade_id for t in new_trades)
            signed_sum = 0
            abs_sum = 0
            for t in new_trades:
                s = t.qty if t.aggressor_side == "BUY" else -t.qty
                signed_sum += s
                abs_sum += t.qty
                self._trade_signs.append((s, t.qty))
            step_imb = signed_sum / max(1.0, float(abs_sum))
        else:
            step_imb = 0.0

        self._flow_ema = (
            (1.0 - self.cfg.flow_ema_alpha) * self._flow_ema
            + self.cfg.flow_ema_alpha * step_imb
        )

        if not one_sided_or_empty and (snap.bid_size + snap.ask_size) > 0:
            assert snap.best_bid is not None and snap.best_ask is not None and snap.mid is not None
            micro = (
                snap.best_bid * snap.ask_size + snap.best_ask * snap.bid_size
            ) / (snap.bid_size + snap.ask_size)
            w_sum = self.cfg.w_mid + self.cfg.w_micro
            base_fv = (self.cfg.w_mid * snap.mid + self.cfg.w_micro * micro) / max(1e-9, w_sum)
        else:
            base_fv = ref_mid

        sigma = math.sqrt(self._var_est)
        nudge = self.cfg.w_flow * self._flow_ema * max(
            self.cfg.flow_nudge_ticks * self.cfg.tick_size, sigma
        )
        fv = max(self.cfg.tick_size, base_fv + nudge)
        self._last_fv = fv
        return fv, sigma, one_sided_or_empty

    def _update_toxicity(self, snap: BookSnapshot, sigma: float) -> float:
        now = snap.timestamp
        new_fills: list[Fill] = self.risk.get_fills(since_trade_id=self._last_agent_trade_id)

        if new_fills:
            self._ticks_since_fill = 0
            for f in new_fills:
                self._last_agent_trade_id = max(self._last_agent_trade_id, f.trade_id)
                if f.taker_id == self.trader_id:
                    agent_side = f.aggressor_side
                else:
                    agent_side = "SELL" if f.aggressor_side == "BUY" else "BUY"

                side_sign = 1 if agent_side == "BUY" else -1
                self._pending_markouts.append((f.timestamp, f.price, side_sign))

                if self._last_fill_side == agent_side:
                    self._fill_streak += 1
                else:
                    self._last_fill_side = agent_side
                    self._fill_streak = 1
        else:
            self._ticks_since_fill += 1
            if self._ticks_since_fill >= 3 and self._fill_streak > 0:
                self._fill_streak = max(0, self._fill_streak - 1)
                if self._fill_streak == 0:
                    self._last_fill_side = None

        ref_mid = snap.mid if snap.mid is not None else snap.mark_price
        while self._pending_markouts and (now - self._pending_markouts[0][0]) >= self.cfg.markout_horizon_k:
            ts, fill_px, side_sign = self._pending_markouts.popleft()
            markout = side_sign * (ref_mid - fill_px)
            self._recent_markouts.append((now, markout))

        # Expire old markouts so historical toxic bursts fade when flow normalizes.
        while self._recent_markouts and (now - self._recent_markouts[0][0]) > self.cfg.markout_memory_ticks:
            self._recent_markouts.popleft()

        # (a) Rolling signed order-flow imbalance
        if self._trade_signs:
            net_flow = sum(s for s, _ in self._trade_signs)
            vol_flow = sum(q for _, q in self._trade_signs)
            ofi = abs(net_flow) / max(1.0, float(vol_flow))
            if not new_fills and self._ticks_since_fill >= 2:
                ofi *= 0.7
        else:
            ofi = 0.0

        # (b) Average negative markout
        if self._recent_markouts:
            avg_markout = sum(m for _, m in self._recent_markouts) / len(self._recent_markouts)
            adv = max(0.0, -avg_markout) / max(self.cfg.tick_size, sigma)
            adv = min(1.5, adv)
        else:
            adv = 0.0

        # (c) One-sided fill streak
        streak_sig = min(1.0, max(0, self._fill_streak - 1) / max(1.0, float(self.cfg.streak_cap)))

        raw_tox = (
            self.cfg.w_tox_ofi * ofi
            + self.cfg.w_tox_markout * adv
            + self.cfg.w_tox_streak * streak_sig
        )

        if raw_tox > self.toxicity_score:
            self.toxicity_score = (
                (1.0 - self.cfg.tox_rise_alpha) * self.toxicity_score
                + self.cfg.tox_rise_alpha * raw_tox
            )
        else:
            self.toxicity_score *= self.cfg.tox_decay

        return self.toxicity_score

    def compute_quotes(self, snap: BookSnapshot, inventory: int) -> tuple[float | None, float | None, int, int]:
        fv, sigma, one_sided_or_empty = self._update_market_signals(snap)
        tox = self._update_toxicity(snap, sigma)

        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1
            return None, None, 0, 0

        if tox >= self.cfg.tox_pull_threshold:
            self.cooldown_remaining = max(0, self.cfg.pull_cooldown_ticks - 1)
            return None, None, 0, 0

        max_inv = self.risk.config.max_inventory
        reservation = fv - inventory * self.cfg.gamma * self._var_est

        base_half = max(
            self.cfg.min_half_spread_ticks * self.cfg.tick_size,
            self.cfg.vol_spread_mult * sigma + 0.5 * self.cfg.gamma * self._var_est,
        )
        if one_sided_or_empty:
            base_half *= 1.5

        tox_excess = max(0.0, tox - self.cfg.tox_widen_threshold)
        tox_half = self.cfg.tox_spread_mult * tox_excess * max(self.cfg.tick_size, sigma)
        half_spread = base_half + tox_half

        bid = max(self.cfg.tick_size, self._round_down(reservation - half_spread))
        ask = self._round_up(reservation + half_spread)
        if bid >= ask:
            ask = round(bid + self.cfg.tick_size, 8)

        # Inventory size scaling; at limit, quote only the reducing side.
        buy_scale = min(1.0, max(0.0, (max_inv - inventory) / max(1, max_inv)))
        sell_scale = min(1.0, max(0.0, (max_inv + inventory) / max(1, max_inv)))

        if tox > self.cfg.tox_size_threshold:
            tox_scale = max(0.2, 1.0 - self.cfg.tox_size_reduction * (tox - self.cfg.tox_size_threshold))
        else:
            tox_scale = 1.0

        max_order = self.risk.config.max_order_size
        base_sz = min(self.cfg.base_order_size, max_order)

        buy_room = max(0, max_inv - inventory)
        sell_room = max(0, max_inv + inventory)

        buy_sz = 0 if buy_room == 0 else min(buy_room, max(1, int(math.floor(base_sz * buy_scale * tox_scale))))
        sell_sz = 0 if sell_room == 0 else min(sell_room, max(1, int(math.floor(base_sz * sell_scale * tox_scale))))

        return bid, ask, buy_sz, sell_sz

    def on_step(self) -> None:
        self.risk.cancel_all()
        if self.risk.check_kill_switch():
            self.last_quotes = (None, None)
            return

        snap = self.risk.get_snapshot()
        acct = self.risk.get_account()
        bid, ask, buy_sz, sell_sz = self.compute_quotes(snap, acct.inventory)
        self.last_quotes = (bid, ask)

        if bid is None or ask is None:
            return

        bid_req = OrderRequest("BUY", buy_sz, bid, "LIMIT") if buy_sz > 0 else None
        ask_req = OrderRequest("SELL", sell_sz, ask, "LIMIT") if sell_sz > 0 else None
        self.risk.submit_quotes(bid_req, ask_req)
