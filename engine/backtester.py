from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from .executor import CostModel, DualLayerExecutor
from .exit_manager import DynamicExitManager
from .liquidation import RollingLiquidationProfile
from .models import (
    Bar,
    ExitReason,
    LiqZone,
    OrderState,
    PendingOrder,
    Position,
    Side,
    TradeRecord,
)
from .signals import SignalGenerator, compute_15m_atr_from_5m


@dataclass
class BacktestResult:
    initial_equity: float
    final_equity: float
    total_return_pct: float
    max_drawdown_pct: float
    total_trades: int
    wins: int
    breakevens: int
    losses: int
    win_rate_pct: float
    profit_factor: float
    avg_r: float
    total_gross_pnl: float
    total_fee_cost: float
    total_slippage_cost: float
    total_funding_cost: float
    total_net_pnl: float
    trades: List[TradeRecord]
    equity_curve: List[Tuple[int, float]]
    exit_attribution: Dict[str, Dict[str, float]]
    symbol_breakdown: Dict[str, Dict[str, float]]
    side_breakdown: Dict[str, Dict[str, float]]


class PortfolioBacktester:
    """
    Multi-symbol, zero-lookahead event-driven backtester for CH-01 Liquidity Engine.
    Advances chronologically across the union of all 5m timestamps.
    """

    def __init__(self, cfg: Dict) -> None:
        self.cfg = cfg
        self.cost_model = CostModel(cfg["costs"])
        self.liq_model = RollingLiquidationProfile(cfg["liquidation_model"])
        self.sig_gen = SignalGenerator(cfg["signal"])
        self.executor = DualLayerExecutor(cfg["execution"], cfg["universe"], self.cost_model)
        self.exit_mgr = DynamicExitManager(cfg["exit"])
        self.initial_equity = float(cfg["execution"].get("initial_equity", 100000.0))
        self.cooldown_bars = int(cfg["signal"].get("cooldown_bars_5m", 12))

    def run(
        self,
        datasets: Dict[str, Tuple[List[Bar], List[Bar], List[Bar]]],
    ) -> BacktestResult:
        """
        datasets: {symbol: (bars_5m, bars_1h, bars_4h)}
        """
        # Index 5m bars by timestamp for synchronized multi-symbol stepping
        sym_5m_map: Dict[str, Dict[int, int]] = {}
        sym_1h_ts: Dict[str, List[int]] = {}
        sym_4h_ts: Dict[str, List[int]] = {}
        all_ts_set = set()

        for sym, (b5, b1h, b4h) in datasets.items():
            sym_5m_map[sym] = {b.ts: i for i, b in enumerate(b5)}
            sym_1h_ts[sym] = [b.ts for b in b1h]
            sym_4h_ts[sym] = [b.ts for b in b4h]
            all_ts_set.update(sym_5m_map[sym].keys())

        timeline = sorted(all_ts_set)

        equity = self.initial_equity
        peak_equity = equity
        max_dd_pct = 0.0

        active_positions: Dict[str, Position] = {}
        pending_orders: Dict[str, PendingOrder] = {}
        trades: List[TradeRecord] = []
        equity_curve: List[Tuple[int, float]] = []

        # Cache hourly liquidation zones per symbol (recomputed only when a new 1h bar closes)
        cached_zones: Dict[str, Tuple[int, List[LiqZone]]] = {}
        last_signal_bar_idx: Dict[str, int] = {}
        signal_seq = 0

        for ts in timeline:
            # --- Phase 1: Update existing positions (funding, 2nd layer fill, exits) ---
            for sym in list(active_positions.keys()):
                idx = sym_5m_map[sym].get(ts)
                if idx is None:
                    continue
                b5 = datasets[sym][0]
                bar = b5[idx]
                pos = active_positions[sym]
                atr_15m = compute_15m_atr_from_5m(b5[max(0, idx - 60) : idx + 1])

                # Apply 8h funding rate if aligned on this bar
                if bar.funding_rate != 0.0:
                    # Positive funding: LONG pays, SHORT receives
                    sign = 1.0 if pos.side == Side.LONG else -1.0
                    pos.funding_paid += pos.notional * bar.funding_rate * sign

                # Manage resting 60% second layer before exit check
                self.executor.step_second_layer_fill(pos, bar, atr_15m)
                if pos.last_market_fill_ts == bar.ts:
                    # Filled at this bar's close: its high/low happened before the fill -> no exit checks
                    continue

                # Evaluate 4-stage dynamic exit (pessimistic SL priority first)
                recent = b5[max(0, idx - 5) : idx + 1]
                exit_decision = self.exit_mgr.evaluate(pos, bar, recent, atr_15m)
                if exit_decision is not None:
                    reason, ref_px, is_limit = exit_decision
                    # If FULL_TP hit on same bar as TP1 before TP1 was taken, credit TP1 partial first
                    if reason == ExitReason.FULL_TP and not pos.tp1_taken:
                        p_tp1 = self.exit_mgr.check_partial_tp1(pos, bar)
                        if p_tp1 is not None:
                            self._apply_partial_tp1(pos, p_tp1[0], p_tp1[1])
                    trade = self._close_position(pos, reason, ref_px, is_limit, bar, atr_15m)
                    equity += trade.net_pnl
                    trades.append(trade)
                    del active_positions[sym]
                else:
                    # SL did not hit -> check TP1 50% Maker partial lock
                    p_tp1 = self.exit_mgr.check_partial_tp1(pos, bar)
                    if p_tp1 is not None:
                        self._apply_partial_tp1(pos, p_tp1[0], p_tp1[1])

            # --- Phase 2: Step pending orders (40% first-layer fills / expirations) ---
            for sym in list(pending_orders.keys()):
                idx = sym_5m_map[sym].get(ts)
                if idx is None:
                    continue
                b5 = datasets[sym][0]
                bar = b5[idx]
                order = pending_orders[sym]
                atr_15m = compute_15m_atr_from_5m(b5[max(0, idx - 60) : idx + 1])

                new_pos = self.executor.step_pending_order(order, bar, atr_15m)
                if order.state == OrderState.EXPIRED:
                    del pending_orders[sym]
                elif new_pos is not None:
                    active_positions[sym] = new_pos
                    del pending_orders[sym]

            # --- Phase 3: Scan for new signals on strictly closed bars (zero look-ahead) ---
            for sym, (b5, b1h, b4h) in datasets.items():
                idx = sym_5m_map[sym].get(ts)
                if idx is None or idx < 20:
                    continue
                if sym in active_positions or sym in pending_orders:
                    continue
                if idx - last_signal_bar_idx.get(sym, -9999) < self.cooldown_bars:
                    continue

                # Strictly closed 1h and 4h bars ending BEFORE or AT current 5m close
                # A 1h bar with open ts T closes at T + 3600s; current 5m bar closes at ts + 300s
                cur_close_ts = ts + 300_000
                n_1h = bisect_right(sym_1h_ts[sym], cur_close_ts - 3_600_000)
                n_4h = bisect_right(sym_4h_ts[sym], cur_close_ts - 14_400_000)
                if n_1h < 24 or n_4h < 6:
                    continue

                # Recompute 7-day rolling liquidation profile once per new closed 1h bar
                prev_n1h, zones = cached_zones.get(sym, (-1, []))
                if n_1h != prev_n1h:
                    lookback_1h = self.liq_model.lookback_days * 24
                    past_1h = b1h[max(0, n_1h - lookback_1h) : n_1h]
                    lookback_4h = self.liq_model.lookback_days * 6
                    past_4h = b4h[max(0, n_4h - lookback_4h) : n_4h]
                    zones = self.liq_model.estimate_zones(
                        sym, past_1h, past_4h, current_price=b5[idx].close
                    )
                    cached_zones[sym] = (n_1h, zones)

                if not zones:
                    continue

                window_5m = b5[max(0, idx - 60) : idx + 1]
                past_4h_bias = b4h[max(0, n_4h - 120) : n_4h]
                sig = self.sig_gen.evaluate(sym, window_5m, zones, signal_seq + 1, bars_4h=past_4h_bias)
                if sig is None:
                    continue

                ok, _ = self.executor.can_accept_signal(sig, active_positions, pending_orders)
                if not ok:
                    continue

                signal_seq += 1
                target_notional = self.executor.calc_target_notional(equity, sig)
                if target_notional <= 0:
                    continue
                pending_orders[sym] = PendingOrder(signal=sig, target_notional=target_notional)
                last_signal_bar_idx[sym] = idx

            # --- Phase 4: Mark-to-market equity & drawdown tracking ---
            mtm_unrealized = 0.0
            for sym, pos in active_positions.items():
                idx = sym_5m_map[sym].get(ts)
                if idx is None:
                    continue
                px = datasets[sym][0][idx].close
                ret = (
                    (px - pos.entry_price) / pos.entry_price
                    if pos.side == Side.LONG
                    else (pos.entry_price - px) / pos.entry_price
                )
                mtm_unrealized += (
                    pos.realized_partial_gross
                    - pos.realized_partial_fee
                    + pos.notional * ret
                    - pos.entry_fee
                    - pos.funding_paid
                )

            mtm_equity = equity + mtm_unrealized
            if mtm_equity > peak_equity:
                peak_equity = mtm_equity
            dd_pct = ((mtm_equity - peak_equity) / peak_equity) * 100.0 if peak_equity > 0 else 0.0
            if dd_pct < max_dd_pct:
                max_dd_pct = dd_pct

            # Sample equity curve hourly to keep memory compact
            if ts % 3_600_000 == 0:
                equity_curve.append((ts, round(mtm_equity, 2)))

        # Force close any remaining open positions at final bar for clean accounting
        for sym, pos in list(active_positions.items()):
            last_bar = datasets[sym][0][-1]
            trade = self._close_position(
                pos, ExitReason.TIME_EXIT, last_bar.close, False, last_bar, 0.0
            )
            equity += trade.net_pnl
            trades.append(trade)

        return self._summarize(equity, max_dd_pct, trades, equity_curve)

    def _apply_partial_tp1(self, pos: Position, tp1_price: float, close_ratio: float) -> None:
        close_notional = pos.notional * close_ratio
        if close_notional <= 0:
            return
        exec_px, fee, slip = self.cost_model.limit_fill(tp1_price, close_notional)
        ret = (
            (exec_px - pos.entry_price) / pos.entry_price
            if pos.side == Side.LONG
            else (pos.entry_price - exec_px) / pos.entry_price
        )
        pos.realized_partial_gross += close_notional * ret
        pos.realized_partial_fee += fee
        pos.realized_partial_slippage += slip
        pos.notional -= close_notional

    def _close_position(
        self,
        pos: Position,
        reason: ExitReason,
        ref_price: float,
        is_limit: bool,
        bar: Bar,
        atr_15m: float,
    ) -> TradeRecord:
        if is_limit:
            exec_px, exit_fee, exit_slip = self.cost_model.limit_fill(ref_price, pos.notional)
        else:
            exec_px, exit_fee, exit_slip = self.cost_model.market_fill(
                pos.side, ref_price, pos.notional, is_exit=True, bar_range=bar.range_size, atr=atr_15m
            )

        ret = (
            (exec_px - pos.entry_price) / pos.entry_price
            if pos.side == Side.LONG
            else (pos.entry_price - exec_px) / pos.entry_price
        )
        gross_pnl = pos.realized_partial_gross + pos.notional * ret
        total_fee = pos.entry_fee + pos.realized_partial_fee + exit_fee
        total_slip = pos.entry_slippage + pos.realized_partial_slippage + exit_slip
        total_funding = pos.funding_paid
        # Note: slippage is already reflected in exec_px vs ref_price; we still report it explicitly.
        net_pnl = gross_pnl - total_fee - total_funding

        full_notional = max(pos.peak_notional, pos.notional)
        risk_usd = full_notional * (pos.r_distance / pos.entry_price)
        r_mult = net_pnl / max(risk_usd, 1e-9)
        hold_hours = max(0.0, (bar.ts - pos.open_ts) / 3_600_000.0)

        return TradeRecord(
            signal_id=pos.signal_id,
            symbol=pos.symbol,
            side=pos.side,
            open_ts=pos.open_ts,
            close_ts=bar.ts,
            entry_price=round(pos.entry_price, 6),
            exit_price=round(exec_px, 6),
            notional=round(full_notional, 2),
            filled_ratio=round(pos.filled_ratio, 3),
            exit_reason=reason,
            gross_pnl=round(gross_pnl, 2),
            fee_cost=round(total_fee, 2),
            slippage_cost=round(total_slip, 2),
            funding_cost=round(total_funding, 2),
            net_pnl=round(net_pnl, 2),
            r_multiple=round(r_mult, 3),
            peak_r=round(pos.peak_r, 3),
            hold_hours=round(hold_hours, 2),
            exhaustion_score=pos.exhaustion_score,
            liq_score=pos.liq_score,
        )

    def _summarize(
        self,
        final_equity: float,
        max_dd_pct: float,
        trades: List[TradeRecord],
        equity_curve: List[Tuple[int, float]],
    ) -> BacktestResult:
        n = len(trades)
        be_band = self.initial_equity * 0.0005  # within +/-0.05% equity treated as breakeven
        wins = sum(1 for t in trades if t.net_pnl > be_band)
        losses = sum(1 for t in trades if t.net_pnl < -be_band)
        breakevens = n - wins - losses

        gross_win = sum(t.net_pnl for t in trades if t.net_pnl > 0)
        gross_loss = abs(sum(t.net_pnl for t in trades if t.net_pnl < 0))
        pf = (gross_win / gross_loss) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
        win_rate = (wins / n * 100.0) if n > 0 else 0.0
        avg_r = (sum(t.r_multiple for t in trades) / n) if n > 0 else 0.0

        exit_attr: Dict[str, Dict[str, float]] = defaultdict(lambda: {"count": 0, "net_pnl": 0.0})
        sym_bd: Dict[str, Dict[str, float]] = defaultdict(lambda: {"count": 0, "wins": 0, "net_pnl": 0.0})
        side_bd: Dict[str, Dict[str, float]] = defaultdict(lambda: {"count": 0, "wins": 0, "net_pnl": 0.0})

        for t in trades:
            ea = exit_attr[t.exit_reason.value]
            ea["count"] += 1
            ea["net_pnl"] = round(ea["net_pnl"] + t.net_pnl, 2)

            sb = sym_bd[t.symbol]
            sb["count"] += 1
            if t.net_pnl > be_band:
                sb["wins"] += 1
            sb["net_pnl"] = round(sb["net_pnl"] + t.net_pnl, 2)

            sdb = side_bd[t.side.value]
            sdb["count"] += 1
            if t.net_pnl > be_band:
                sdb["wins"] += 1
            sdb["net_pnl"] = round(sdb["net_pnl"] + t.net_pnl, 2)

        return BacktestResult(
            initial_equity=round(self.initial_equity, 2),
            final_equity=round(final_equity, 2),
            total_return_pct=round((final_equity - self.initial_equity) / self.initial_equity * 100.0, 2),
            max_drawdown_pct=round(max_dd_pct, 2),
            total_trades=n,
            wins=wins,
            breakevens=breakevens,
            losses=losses,
            win_rate_pct=round(win_rate, 2),
            profit_factor=round(pf, 2),
            avg_r=round(avg_r, 3),
            total_gross_pnl=round(sum(t.gross_pnl for t in trades), 2),
            total_fee_cost=round(sum(t.fee_cost for t in trades), 2),
            total_slippage_cost=round(sum(t.slippage_cost for t in trades), 2),
            total_funding_cost=round(sum(t.funding_cost for t in trades), 2),
            total_net_pnl=round(sum(t.net_pnl for t in trades), 2),
            trades=trades,
            equity_curve=equity_curve,
            exit_attribution=dict(exit_attr),
            symbol_breakdown=dict(sym_bd),
            side_breakdown=dict(side_bd),
        )
