from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

from .models import Bar, ExitReason, Position, Side


class DynamicExitManager:
    """
    CH-01 V3 Partial-TP + Tail-Trailing Dynamic Exit Controller:
      1. Hard SL / BE SL / Trailing SL (checked FIRST on every bar — pessimistic fill priority)
      2. TP1 Partial Lock (default +1.10R): close 50% via Maker limit + move SL to breakeven (+fee buffer)
      3. Full TP2 target (remaining 50% tail)
      4. Early Swing Lock (only after TP1 taken or deep profit >= 1.40R with 5m stall)
      5. Wide Tail Trailing (activates >= +1.60R so normal 5m pullbacks don't clip good runners)
    """

    def __init__(self, cfg: Dict) -> None:
        self.tp1_r: float = float(cfg.get("tp1_r", 1.10))
        self.tp1_close_ratio: float = float(cfg.get("tp1_close_ratio", 0.50))
        self.be_trigger_r: float = float(cfg.get("be_trigger_r", 0.90))
        self.be_time_hours: float = float(cfg.get("be_time_hours", 8.0))
        self.be_time_min_r: float = float(cfg.get("be_time_min_r", 0.50))
        self.fee_buffer_pct: float = float(cfg.get("fee_buffer_pct", 0.0012))
        self.early_lock_min_r: float = float(cfg.get("early_lock_min_r", 1.40))
        self.early_lock_max_r: float = float(cfg.get("early_lock_max_r", 2.20))
        self.trail_trigger_r: float = float(cfg.get("trail_trigger_r", 1.60))
        self.trail_r_offset: float = float(cfg.get("trail_r_offset", 0.60))
        self.trail_atr_mult: float = float(cfg.get("trail_atr_mult", 2.0))
        self.max_hold_hours: float = float(cfg.get("max_hold_hours", 48.0))

    @staticmethod
    def _tighten_sl(side: Side, current_sl: float, candidate_sl: float) -> float:
        if side == Side.LONG:
            return max(current_sl, candidate_sl)
        return min(current_sl, candidate_sl)

    @staticmethod
    def _reverse_stall_detected(side: Side, recent_bars: Sequence[Bar]) -> bool:
        if len(recent_bars) < 2:
            return False
        cur = recent_bars[-1]
        prev = recent_bars[-2]
        if side == Side.LONG:
            wick_reject = cur.upper_wick_ratio >= 0.45 and cur.cvd_delta < 0
            double_reject = (
                cur.upper_wick_ratio >= 0.35
                and prev.upper_wick_ratio >= 0.35
                and cur.close < cur.open
            )
            return wick_reject or double_reject
        else:
            wick_reject = cur.lower_wick_ratio >= 0.45 and cur.cvd_delta > 0
            double_reject = (
                cur.lower_wick_ratio >= 0.35
                and prev.lower_wick_ratio >= 0.35
                and cur.close > cur.open
            )
            return wick_reject or double_reject

    def tp1_price(self, pos: Position) -> float:
        offset = pos.r_distance * self.tp1_r
        return pos.entry_price + offset if pos.side == Side.LONG else pos.entry_price - offset

    def check_partial_tp1(self, pos: Position, bar: Bar) -> Optional[Tuple[float, float]]:
        """
        Check if TP1 limit is strictly penetrated on this bar (after SL check passed).
        Returns (tp1_price, close_ratio) or None.
        """
        if pos.tp1_taken or self.tp1_close_ratio <= 0:
            return None
        tp1_px = self.tp1_price(pos)
        hit = (pos.side == Side.LONG and bar.high > tp1_px) or (
            pos.side == Side.SHORT and bar.low < tp1_px
        )
        if not hit:
            return None

        # Move SL to breakeven (+fee buffer) upon taking TP1
        be_px = (
            pos.entry_price * (1.0 + self.fee_buffer_pct)
            if pos.side == Side.LONG
            else pos.entry_price * (1.0 - self.fee_buffer_pct)
        )
        pos.current_sl = self._tighten_sl(pos.side, pos.current_sl, be_px)
        pos.is_breakeven_protected = True
        pos.tp1_taken = True
        return tp1_px, self.tp1_close_ratio

    def evaluate(
        self,
        pos: Position,
        bar: Bar,
        recent_bars: Sequence[Bar],
        atr_15m: float,
    ) -> Optional[Tuple[ExitReason, float, bool]]:
        """
        Evaluate full-close exit conditions on current 5m bar.
        Returns (ExitReason, reference_exit_price, is_limit_fill) or None.
        Pessimistic priority: SL is ALWAYS evaluated before TP on the same bar.
        """
        # 1. Check stop-loss (hard / BE / trailing) FIRST
        if pos.side == Side.LONG and bar.low <= pos.current_sl:
            exit_px = min(bar.open, pos.current_sl) if bar.open < pos.current_sl else pos.current_sl
            if pos.trailing_active:
                return ExitReason.TRAILING_TP, exit_px, False
            if pos.tp1_taken:
                return ExitReason.TP1_THEN_BE, exit_px, False
            if pos.is_breakeven_protected:
                return ExitReason.BE_EXIT, exit_px, False
            return ExitReason.STOP_LOSS, exit_px, False

        if pos.side == Side.SHORT and bar.high >= pos.current_sl:
            exit_px = max(bar.open, pos.current_sl) if bar.open > pos.current_sl else pos.current_sl
            if pos.trailing_active:
                return ExitReason.TRAILING_TP, exit_px, False
            if pos.tp1_taken:
                return ExitReason.TP1_THEN_BE, exit_px, False
            if pos.is_breakeven_protected:
                return ExitReason.BE_EXIT, exit_px, False
            return ExitReason.STOP_LOSS, exit_px, False

        # Update peak excursion using intrabar favorable extreme (before TP2 so FULL_TP trades
        # record their true peak_r)
        if pos.side == Side.LONG:
            if bar.high > pos.peak_price:
                pos.peak_price = bar.high
        else:
            if bar.low < pos.peak_price:
                pos.peak_price = bar.low

        peak_r_now = pos.unrealized_r(pos.peak_price)
        pos.peak_r = max(pos.peak_r, peak_r_now)

        # 2. Check full TP2 (strict penetration for maker TP limit)
        if pos.side == Side.LONG and bar.high > pos.tp_price:
            return ExitReason.FULL_TP, pos.tp_price, True
        if pos.side == Side.SHORT and bar.low < pos.tp_price:
            return ExitReason.FULL_TP, pos.tp_price, True
        curr_r = pos.unrealized_r(bar.close)
        hold_hours = (bar.ts - pos.open_ts) / 3_600_000.0

        # 3. Max hold timeout
        if hold_hours >= self.max_hold_hours:
            return ExitReason.TIME_EXIT, bar.close, False

        # 4. Early Swing Lock (only in deep profit >= 1.40R with 5m reverse stall)
        if (
            self.early_lock_min_r <= curr_r <= self.early_lock_max_r
            and self._reverse_stall_detected(pos.side, recent_bars)
        ):
            return ExitReason.EARLY_SWING_LOCK, bar.close, False

        # 5. Move SL to Breakeven (+fee buffer)
        should_be = (pos.peak_r >= self.be_trigger_r) or (
            hold_hours >= self.be_time_hours and curr_r >= self.be_time_min_r
        )
        if not pos.is_breakeven_protected and should_be:
            be_px = (
                pos.entry_price * (1.0 + self.fee_buffer_pct)
                if pos.side == Side.LONG
                else pos.entry_price * (1.0 - self.fee_buffer_pct)
            )
            pos.current_sl = self._tighten_sl(pos.side, pos.current_sl, be_px)
            pos.is_breakeven_protected = True

        # 6. Activate & update wide tail trailing TP (only after >= 1.60R)
        if pos.peak_r >= self.trail_trigger_r:
            pos.trailing_active = True
            offset = max(self.trail_r_offset * pos.r_distance, self.trail_atr_mult * atr_15m)
            cand_sl = (
                pos.peak_price - offset if pos.side == Side.LONG else pos.peak_price + offset
            )
            pos.current_sl = self._tighten_sl(pos.side, pos.current_sl, cand_sl)

        return None
