from __future__ import annotations

from typing import Dict, Optional, Tuple

from .models import Bar, LiquiditySignal, OrderState, PendingOrder, Position, Side


class CostModel:
    """Realistic transaction cost model (Taker/Maker fees + dynamic volatility slippage)."""

    def __init__(self, cfg: Dict) -> None:
        self.taker_fee: float = float(cfg.get("taker_fee", 0.0005))
        self.maker_fee: float = float(cfg.get("maker_fee", 0.0002))
        self.base_slippage: float = float(cfg.get("base_slippage", 0.0002))
        self.high_vol_slippage: float = float(cfg.get("high_vol_slippage", 0.0005))
        self.high_vol_bar_atr_mult: float = float(cfg.get("high_vol_bar_atr_mult", 2.0))

    def market_fill(
        self,
        side: Side,
        ref_price: float,
        notional: float,
        is_exit: bool,
        bar_range: float = 0.0,
        atr: float = 0.0,
    ) -> Tuple[float, float, float]:
        """
        Returns (exec_price, fee_usd, slippage_usd).
        Slippage always works against the trader.
        """
        is_high_vol = atr > 0 and bar_range > self.high_vol_bar_atr_mult * atr
        slip_rate = self.high_vol_slippage if is_high_vol else self.base_slippage

        adverse_up = (side == Side.LONG and not is_exit) or (side == Side.SHORT and is_exit)
        exec_price = ref_price * (1.0 + slip_rate) if adverse_up else ref_price * (1.0 - slip_rate)
        fee_usd = notional * self.taker_fee
        slip_usd = notional * slip_rate
        return exec_price, fee_usd, slip_usd

    def limit_fill(self, limit_price: float, notional: float) -> Tuple[float, float, float]:
        """Maker limit fill: zero slippage, maker fee only."""
        return limit_price, notional * self.maker_fee, 0.0


class DualLayerExecutor:
    """
    CH-01 40/60 Dual-Layer Zone Execution State Machine
    with strict No-Add-On invariant and BTC/ETH correlation guard.
    """

    CORR_PAIRS = {"BTCUSDT": "ETHUSDT", "ETHUSDT": "BTCUSDT"}

    def __init__(self, exec_cfg: Dict, universe_cfg: Dict, cost_model: CostModel) -> None:
        self.first_ratio: float = float(exec_cfg.get("first_layer_ratio", 0.40))
        self.second_ratio: float = float(exec_cfg.get("second_layer_ratio", 0.60))
        self.allow_addon: bool = bool(exec_cfg.get("allow_addon", False))
        if self.allow_addon:
            raise ValueError("CH-01 No-Add-On invariant violated: allow_addon must remain False.")
        self.risk_per_trade_pct: float = float(exec_cfg.get("risk_per_trade_pct", 0.012))
        self.max_notional_equity_mult: float = float(exec_cfg.get("max_notional_equity_mult", 4.0))

        self.max_concurrent: int = int(universe_cfg.get("max_concurrent_positions", 2))
        self.correlation_guard: bool = bool(universe_cfg.get("correlation_guard", True))
        self.symbol_max_lev: Dict[str, float] = {
            k: float(v) for k, v in universe_cfg.get("symbol_max_leverage", {}).items()
        }
        self.costs = cost_model

    def calc_target_notional(self, equity: float, signal: LiquiditySignal) -> float:
        entry_mid = signal.zone_mid
        sl_dist_pct = max(abs(entry_mid - signal.sl_price) / entry_mid, 1e-6)
        risk_usd = equity * self.risk_per_trade_pct
        raw_notional = risk_usd / sl_dist_pct
        sym_lev = self.symbol_max_lev.get(signal.symbol, 50.0)
        cap_notional = equity * min(self.max_notional_equity_mult, sym_lev * 0.25)
        return round(min(raw_notional, cap_notional), 2)

    def can_accept_signal(
        self,
        signal: LiquiditySignal,
        active_positions: Dict[str, Position],
        pending_orders: Dict[str, PendingOrder],
    ) -> Tuple[bool, str]:
        if signal.symbol in active_positions or signal.symbol in pending_orders:
            return False, "SYMBOL_ALREADY_ACTIVE"
        if len(active_positions) + len(pending_orders) >= self.max_concurrent:
            return False, "MAX_CONCURRENT_REACHED"
        if self.correlation_guard:
            peer = self.CORR_PAIRS.get(signal.symbol)
            if peer:
                if peer in active_positions:
                    p = active_positions[peer]
                    if p.side == signal.side and not p.is_breakeven_protected:
                        return False, f"CORR_GUARD_ACTIVE_{peer}"
                if peer in pending_orders and pending_orders[peer].signal.side == signal.side:
                    return False, f"CORR_GUARD_PENDING_{peer}"
        return True, "OK"

    @staticmethod
    def _is_pre_fill_invalidated(sig: LiquiditySignal, bar: Bar) -> bool:
        """Invalidate pending signal if price hits SL or already runs 80% to TP before entry."""
        if sig.side == Side.LONG:
            if bar.low <= sig.sl_price:
                return True
            run_target = sig.zone_mid + 0.80 * (sig.tp_price - sig.zone_mid)
            if bar.high >= run_target:
                return True
        else:
            if bar.high >= sig.sl_price:
                return True
            run_target = sig.zone_mid - 0.80 * (sig.zone_mid - sig.tp_price)
            if bar.low <= run_target:
                return True
        return False

    def step_pending_order(
        self,
        order: PendingOrder,
        bar: Bar,
        atr: float,
    ) -> Optional[Position]:
        """
        Advance a PENDING order on a strictly future bar.
        Returns a newly opened Position (with 40% or 100% filled) when first layer fills,
        or None if still PENDING / EXPIRED.
        """
        sig = order.signal
        if order.state != OrderState.PENDING:
            return None

        if bar.ts >= sig.expire_ts or self._is_pre_fill_invalidated(sig, bar):
            order.state = OrderState.EXPIRED
            return None

        z_low, z_high = sig.zone_low, sig.zone_high
        z_mid = sig.zone_mid
        z_width = max(z_high - z_low, 1e-12)

        # Check whether bar enters the zone (use bar.open if already inside, else bar touch)
        open_in_zone = z_low <= bar.open <= z_high
        touched_zone = not (bar.high < z_low or bar.low > z_high)
        if not touched_zone:
            # Outside zone: keep resting mid limit order
            order.resting_limit_price = z_mid
            order.resting_limit_notional = order.target_notional * self.first_ratio
            return None

        # Price entered zone -> execute 40% first layer
        first_notional = order.target_notional * self.first_ratio
        second_notional = order.target_notional * self.second_ratio

        if open_in_zone:
            ref_px = bar.open
            adv_pos = (
                (z_high - ref_px) / z_width if sig.side == Side.LONG else (ref_px - z_low) / z_width
            )
            is_adv = adv_pos >= 0.60
            exec_px, fee, slip = self.costs.market_fill(
                sig.side, ref_px, first_notional, is_exit=False, bar_range=bar.range_size, atr=atr
            )
            order.add_fill(exec_px, first_notional, fee, slip, bar.ts)
            # Rest 60% limit at midpoint (or deeper 25% edge if already in advantage zone)
            limit_px = (
                (z_low + 0.25 * z_width if sig.side == Side.LONG else z_high - 0.25 * z_width)
                if is_adv
                else z_mid
            )
        else:
            # Price entered from outside: check if mid limit was strictly penetrated
            penetrated_mid = (
                (sig.side == Side.LONG and bar.low < z_mid)
                or (sig.side == Side.SHORT and bar.high > z_mid)
            )
            if penetrated_mid:
                exec_px, fee, slip = self.costs.limit_fill(z_mid, first_notional)
                order.add_fill(exec_px, first_notional, fee, slip, bar.ts)
                limit_px = z_low + 0.25 * z_width if sig.side == Side.LONG else z_high - 0.25 * z_width
            else:
                # Touched outer edge of zone -> market fill 40% near edge, rest 60% at mid
                edge_px = z_high if sig.side == Side.LONG else z_low
                exec_px, fee, slip = self.costs.market_fill(
                    sig.side, edge_px, first_notional, is_exit=False, bar_range=bar.range_size, atr=atr
                )
                order.add_fill(exec_px, first_notional, fee, slip, bar.ts)
                limit_px = z_mid

        order.state = OrderState.PARTIAL_40
        order.resting_limit_price = round(limit_px, 6)
        order.resting_limit_notional = second_notional

        pos = Position(
            signal_id=sig.signal_id,
            symbol=sig.symbol,
            side=sig.side,
            open_ts=bar.ts,
            entry_price=order.avg_entry_price,
            notional=order.filled_notional,
            initial_sl=sig.sl_price,
            current_sl=sig.sl_price,
            tp_price=sig.tp_price,
            entry_fee=order.total_fee,
            entry_slippage=order.total_slippage,
            peak_price=order.avg_entry_price,
            filled_ratio=order.filled_ratio,
            addon_count=0,
            resting_limit_price=order.resting_limit_price,
            resting_limit_notional=order.resting_limit_notional,
            expire_ts=sig.expire_ts,
            zone_low=z_low,
            zone_high=z_high,
            target_notional=order.target_notional,
            exhaustion_score=sig.exhaustion_score,
            liq_score=sig.liq_score,
        )
        return pos

    def step_second_layer_fill(self, pos: Position, bar: Bar, atr: float) -> bool:
        """
        Manage the resting 60% second layer for a PARTIAL_40 position.
        Strictly NOT an add-on beyond 100% target_notional.
        Returns True if second layer filled on this bar.
        """
        if pos.filled_ratio >= 0.999 or pos.resting_limit_notional <= 0:
            return False

        limit_px = pos.resting_limit_price
        rem_notional = pos.resting_limit_notional

        # Case 1: Resting 60% limit order strictly penetrated -> Maker fill
        if limit_px is not None:
            penetrated = (
                (pos.side == Side.LONG and bar.low < limit_px)
                or (pos.side == Side.SHORT and bar.high > limit_px)
            )
            if penetrated:
                # In-zone Maker fill: price is at/near zone mid, so risk stays ~planned (no cap needed)
                px, fee, slip = self.costs.limit_fill(limit_px, rem_notional)
                self._merge_second_layer(pos, px, rem_notional, fee, slip)
                return True

        # Case 2: Breakout chase or near-expiry in-zone market fallback
        breakout_chase = (
            (pos.side == Side.LONG and bar.close > pos.zone_high)
            or (pos.side == Side.SHORT and bar.close < pos.zone_low)
        )
        near_expiry_in_zone = (
            bar.ts >= pos.expire_ts - 300_000 and pos.zone_low <= bar.close <= pos.zone_high
        )
        if breakout_chase or near_expiry_in_zone:
            # Risk-cap the chase: price has moved away from the zone, so the fixed initial SL is
            # now much farther away. Only add as much as keeps total risk within the planned budget.
            est_px = bar.close * (1.0 + self.costs.base_slippage if pos.side == Side.LONG else 1.0 - self.costs.base_slippage)
            fill_notional = self._risk_capped_notional(pos, est_px, rem_notional)
            if fill_notional <= 0:
                self._cancel_second_layer(pos)
                return False
            px, fee, slip = self.costs.market_fill(
                pos.side, bar.close, fill_notional, is_exit=False, bar_range=bar.range_size, atr=atr
            )
            self._merge_second_layer(pos, px, fill_notional, fee, slip)
            pos.last_market_fill_ts = bar.ts
            return True

        # Case 3: Expired outside zone -> cancel resting 60%, keep 40% running
        if bar.ts >= pos.expire_ts:
            pos.resting_limit_price = None
            pos.resting_limit_notional = 0.0

        return False

    @staticmethod
    def planned_risk_usd(pos: Position) -> float:
        """Risk budget the position was sized for: full target notional at zone mid vs initial SL."""
        mid = (pos.zone_low + pos.zone_high) / 2.0
        if mid <= 0:
            return 0.0
        return pos.target_notional * abs(pos.initial_sl - mid) / mid

    @staticmethod
    def current_risk_usd(pos: Position) -> float:
        if pos.entry_price <= 0:
            return 0.0
        return pos.notional * abs(pos.initial_sl - pos.entry_price) / pos.entry_price

    def _risk_capped_notional(self, pos: Position, fill_px: float, rem_notional: float) -> float:
        """
        Largest 2nd-layer notional (<= rem_notional) such that total position risk to the initial SL
        stays within the planned risk budget. Returns 0 if the remaining fill would be dust (<10%).
        """
        per_unit = (
            (fill_px - pos.initial_sl) / fill_px if pos.side == Side.LONG else (pos.initial_sl - fill_px) / fill_px
        )
        if per_unit <= 0:
            return 0.0  # fill price already beyond SL -> never add
        budget_left = self.planned_risk_usd(pos) - self.current_risk_usd(pos)
        allowed = max(0.0, min(rem_notional, budget_left / per_unit))
        if allowed < 0.10 * rem_notional:
            return 0.0
        return allowed

    @staticmethod
    def _cancel_second_layer(pos: Position) -> None:
        pos.resting_limit_price = None
        pos.resting_limit_notional = 0.0

    @staticmethod
    def _merge_second_layer(
        pos: Position, exec_px: float, notional: float, fee: float, slip: float
    ) -> None:
        new_total = pos.notional + notional
        pos.entry_price = (pos.entry_price * pos.notional + exec_px * notional) / new_total
        pos.notional = new_total
        pos.peak_notional = max(pos.peak_notional, new_total)
        pos.entry_fee += fee
        pos.entry_slippage += slip
        pos.filled_ratio = min(1.0, pos.notional / max(pos.target_notional, 1e-9))
        pos.resting_limit_price = None
        pos.resting_limit_notional = 0.0
