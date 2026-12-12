from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

from .models import Bar, LiqZone, LiquiditySignal, Side


def compute_atr(bars: Sequence[Bar], period: int = 14) -> float:
    if len(bars) < 2:
        return 0.0
    trs: List[float] = []
    start = max(1, len(bars) - period)
    for i in range(start, len(bars)):
        cur = bars[i]
        prev_close = bars[i - 1].close
        tr = max(
            cur.high - cur.low,
            abs(cur.high - prev_close),
            abs(cur.low - prev_close),
        )
        trs.append(tr)
    return sum(trs) / max(len(trs), 1)


def compute_15m_atr_from_5m(bars_5m: Sequence[Bar], period: int = 14) -> float:
    """Aggregate recent 5m bars into synthetic 15m bars to compute ATR_15m."""
    need = (period + 2) * 3
    subset = bars_5m[-need:] if len(bars_5m) >= need else bars_5m
    agg: List[Bar] = []
    for i in range(0, len(subset) - 2, 3):
        chunk = subset[i : i + 3]
        agg.append(
            Bar(
                ts=chunk[0].ts,
                open=chunk[0].open,
                high=max(c.high for c in chunk),
                low=min(c.low for c in chunk),
                close=chunk[-1].close,
                volume=sum(c.volume for c in chunk),
                quote_volume=sum(c.quote_volume for c in chunk),
                taker_buy_volume=sum(c.taker_buy_volume for c in chunk),
                oi=chunk[-1].oi,
            )
        )
    if len(agg) < 3:
        return compute_atr(bars_5m, period=14) * 1.73
    return compute_atr(agg, period=period)


def compute_ema_series(values: Sequence[float], period: int) -> List[float]:
    if not values:
        return []
    k = 2.0 / (period + 1.0)
    out = [values[0]]
    for v in values[1:]:
        out.append(v * k + out[-1] * (1.0 - k))
    return out


def classify_htf_bias(bars_4h: Sequence[Bar]) -> str:
    """
    Classify 4H macro regime using strictly closed 4H bars:
      - 'BEAR': close < EMA20 < EMA50 and EMA20 sloping down (blocks counter-trend LONGs)
      - 'BULL': close > EMA20 > EMA50 and EMA20 sloping up   (blocks counter-trend SHORTs)
      - 'RANGE': mixed / transitional
    """
    if len(bars_4h) < 55:
        return "RANGE"
    closes = [b.close for b in bars_4h[-120:]]
    ema20 = compute_ema_series(closes, 20)
    ema50 = compute_ema_series(closes, 50)
    cur_c = closes[-1]
    e20 = ema20[-1]
    e50 = ema50[-1]
    e20_prev = ema20[-4]

    if cur_c < e20 < e50 and e20 < e20_prev:
        return "BEAR"
    if cur_c > e20 > e50 and e20 > e20_prev:
        return "BULL"
    return "RANGE"


class SignalGenerator:
    """
    CH-01 Liquidation Sweep + Momentum Exhaustion Signal Generator (V2).
    Evaluates strictly past 5m bars against active HIGH/EXTREME liquidation zones
    with optional 4H HTF Bias Gate to block counter-trend knife-catching.
    """

    def __init__(self, cfg: Dict) -> None:
        self.htf_bias_gate: bool = bool(cfg.get("htf_bias_gate", True))
        self.long_requires_bull_4h: bool = bool(cfg.get("long_requires_bull_4h", True))
        self.min_exhaustion_score: float = float(cfg.get("min_exhaustion_score", 75.0))
        self.wick_ratio_min: float = float(cfg.get("wick_ratio_min", 0.45))
        self.oi_drop_threshold_pct: float = float(cfg.get("oi_drop_threshold_pct", -0.004))
        self.taker_ratio_short_max: float = float(cfg.get("taker_ratio_short_max", 0.48))
        self.taker_ratio_long_min: float = float(cfg.get("taker_ratio_long_min", 0.52))
        self.kill_switch_atr_mult: float = float(cfg.get("kill_switch_atr_mult", 1.8))
        self.kill_switch_oi_surge_pct: float = float(cfg.get("kill_switch_oi_surge_pct", 0.008))
        self.entry_valid_hours: float = float(cfg.get("entry_valid_hours", 4.0))
        self.zone_atr_mult: float = float(cfg.get("zone_atr_mult", 0.6))
        self.zone_min_pct: float = float(cfg.get("zone_min_pct", 0.004))
        self.sl_atr_buffer: float = float(cfg.get("sl_atr_buffer", 0.35))
        self.sl_min_pct: float = float(cfg.get("sl_min_pct", 0.016))
        self.sl_max_pct: float = float(cfg.get("sl_max_pct", 0.032))
        self.tp_r_multiple: float = float(cfg.get("tp_r_multiple", 2.0))

    def _oi_change_pct(self, bars_5m: Sequence[Bar], window: int = 6) -> Optional[float]:
        if len(bars_5m) <= window:
            return None
        cur_oi = bars_5m[-1].oi
        prev_oi = bars_5m[-1 - window].oi
        if cur_oi <= 0 or prev_oi <= 0:
            return None
        return (cur_oi - prev_oi) / prev_oi

    def _score_exhaustion(
        self,
        side: Side,
        zone: LiqZone,
        bars_5m: Sequence[Bar],
        atr_15m: float,
    ) -> Tuple[float, bool, List[str]]:
        """
        Returns (score_0_100, kill_switch_triggered, reasons).
        """
        recent3 = bars_5m[-3:]
        cur = bars_5m[-1]
        prev = bars_5m[-2]
        reasons: List[str] = []

        # 4. Kill Switch: strong momentum expansion + fresh OI buildup -> continuation, reject fade
        oi_chg = self._oi_change_pct(bars_5m, window=6)
        body_15m = abs(recent3[-1].close - recent3[0].open)
        if atr_15m > 0 and body_15m > self.kill_switch_atr_mult * atr_15m:
            strong_dir = (
                (side == Side.SHORT and recent3[-1].close > recent3[0].open)
                or (side == Side.LONG and recent3[-1].close < recent3[0].open)
            )
            oi_surging = (oi_chg is not None and oi_chg > self.kill_switch_oi_surge_pct)
            if strong_dir and (oi_surging or oi_chg is None):
                return 0.0, True, ["KILL_SWITCH_STRONG_CONTINUATION"]

        score = 15.0  # Passed kill-switch gate

        # 1. Price rejection / wick reclaim (max 30 pts)
        if side == Side.SHORT:
            max_wick = max(cur.upper_wick_ratio, prev.upper_wick_ratio)
            reclaimed = cur.close <= zone.price_high and prev.close <= zone.price_high
            bear_close = cur.close < cur.open
            if max_wick >= self.wick_ratio_min:
                score += 20.0
                reasons.append(f"upper_wick={max_wick:.2f}")
            elif max_wick >= self.wick_ratio_min * 0.75:
                score += 10.0
            if reclaimed and bear_close:
                score += 10.0
                reasons.append("reclaim_bear_close")
            elif reclaimed:
                score += 5.0
        else:
            max_wick = max(cur.lower_wick_ratio, prev.lower_wick_ratio)
            reclaimed = cur.close >= zone.price_low and prev.close >= zone.price_low
            bull_close = cur.close > cur.open
            if max_wick >= self.wick_ratio_min:
                score += 20.0
                reasons.append(f"lower_wick={max_wick:.2f}")
            elif max_wick >= self.wick_ratio_min * 0.75:
                score += 10.0
            if reclaimed and bull_close:
                score += 10.0
                reasons.append("reclaim_bull_close")
            elif reclaimed:
                score += 5.0

        # 2. OI deleveraging drop (max 30 pts)
        if oi_chg is not None:
            if oi_chg <= self.oi_drop_threshold_pct:
                score += 30.0
                reasons.append(f"oi_drop={oi_chg*100:.2f}%")
            elif oi_chg <= self.oi_drop_threshold_pct * 0.4:
                score += 18.0
                reasons.append(f"oi_mild_drop={oi_chg*100:.2f}%")
            elif oi_chg <= 0.0:
                score += 8.0
        else:
            # Fallback proxy when historical OI unavailable: high-volume stall bar
            avg_vol = sum(b.volume for b in bars_5m[-15:-3]) / max(len(bars_5m[-15:-3]), 1)
            if avg_vol > 0 and max(cur.volume, prev.volume) >= 1.8 * avg_vol:
                score += 18.0
                reasons.append("vol_climax_proxy")

        # 3. CVD / Taker absorption divergence (max 25 pts)
        if side == Side.SHORT:
            taker_weak = cur.taker_buy_ratio <= self.taker_ratio_short_max
            cvd_div = (
                max(b.high for b in recent3) >= max(b.high for b in bars_5m[-6:-3])
                and cur.cvd_delta < 0
            )
            if taker_weak:
                score += 15.0
                reasons.append(f"taker_ratio={cur.taker_buy_ratio:.2f}")
            if cvd_div:
                score += 10.0
                reasons.append("cvd_bear_div")
        else:
            taker_strong = cur.taker_buy_ratio >= self.taker_ratio_long_min
            cvd_div = (
                min(b.low for b in recent3) <= min(b.low for b in bars_5m[-6:-3])
                and cur.cvd_delta > 0
            )
            if taker_strong:
                score += 15.0
                reasons.append(f"taker_ratio={cur.taker_buy_ratio:.2f}")
            if cvd_div:
                score += 10.0
                reasons.append("cvd_bull_div")

        # Bonus for structure confluence (4H BSL/SSL) or EXTREME liquidation bucket
        if zone.has_structure_confluence:
            score = min(100.0, score + 5.0)
            reasons.append("4h_structure_conf")
        if zone.liq_score >= 150.0:
            score = min(100.0, score + 5.0)
            reasons.append("extreme_liq")

        return round(score, 2), False, reasons

    def evaluate(
        self,
        symbol: str,
        bars_5m: Sequence[Bar],
        zones: Sequence[LiqZone],
        signal_seq: int,
        bars_4h: Sequence[Bar] = (),
    ) -> Optional[LiquiditySignal]:
        """
        Inspect recent 3 x 5m bars for a sweep into any HIGH/EXTREME zone
        followed by momentum exhaustion. Returns the highest-scoring valid signal or None.
        """
        if len(bars_5m) < 20 or not zones:
            return None

        htf_bias = classify_htf_bias(bars_4h) if (self.htf_bias_gate and bars_4h) else "RANGE"

        atr_15m = compute_15m_atr_from_5m(bars_5m, period=14)
        if atr_15m <= 0:
            return None

        recent3 = bars_5m[-3:]
        cur = bars_5m[-1]
        best_sig: Optional[LiquiditySignal] = None

        for zone in zones:
            if zone.side == "SHORT_LIQ":
                if htf_bias == "BULL":
                    continue
                # Price swept upward into short liquidation cluster -> fade SHORT
                sweep_high = max(b.high for b in recent3)
                if sweep_high < zone.price_low:
                    continue
                side = Side.SHORT
                sweep_extreme = max(sweep_high, zone.price_high)
            else:
                if htf_bias == "BEAR":
                    continue
                if self.long_requires_bull_4h and bars_4h and htf_bias != "BULL":
                    continue
                # Price swept downward into long liquidation cluster -> fade LONG
                sweep_low = min(b.low for b in recent3)
                if sweep_low > zone.price_high:
                    continue
                side = Side.LONG
                sweep_extreme = min(sweep_low, zone.price_low)

            score, killed, reasons = self._score_exhaustion(side, zone, bars_5m, atr_15m)
            if killed or score < self.min_exhaustion_score:
                continue

            # Build entry zone, SL, TP
            p_ref = cur.close
            band_w = max(self.zone_atr_mult * atr_15m, p_ref * self.zone_min_pct)
            if side == Side.SHORT:
                zone_low = p_ref - 0.20 * band_w
                zone_high = p_ref + 0.80 * band_w
                entry_mid = (zone_low + zone_high) / 2.0
                raw_sl = sweep_extreme + self.sl_atr_buffer * atr_15m
                sl_dist_pct = (raw_sl - entry_mid) / entry_mid
                sl_dist_pct = min(max(sl_dist_pct, self.sl_min_pct), self.sl_max_pct)
                sl_price = entry_mid * (1.0 + sl_dist_pct)
                tp_price = entry_mid * (1.0 - sl_dist_pct * self.tp_r_multiple)
            else:
                zone_low = p_ref - 0.80 * band_w
                zone_high = p_ref + 0.20 * band_w
                entry_mid = (zone_low + zone_high) / 2.0
                raw_sl = sweep_extreme - self.sl_atr_buffer * atr_15m
                sl_dist_pct = (entry_mid - raw_sl) / entry_mid
                sl_dist_pct = min(max(sl_dist_pct, self.sl_min_pct), self.sl_max_pct)
                sl_price = entry_mid * (1.0 - sl_dist_pct)
                tp_price = entry_mid * (1.0 + sl_dist_pct * self.tp_r_multiple)

            expire_ts = cur.ts + int(self.entry_valid_hours * 3_600_000)
            sig = LiquiditySignal(
                signal_id=f"{symbol}-{side.value}-{signal_seq}",
                symbol=symbol,
                side=side,
                created_ts=cur.ts,
                expire_ts=expire_ts,
                zone_low=round(zone_low, 6),
                zone_high=round(zone_high, 6),
                sl_price=round(sl_price, 6),
                tp_price=round(tp_price, 6),
                exhaustion_score=score,
                liq_score=zone.liq_score,
                sweep_extreme=round(sweep_extreme, 6),
                reasons=reasons,
            )
            if best_sig is None or sig.exhaustion_score > best_sig.exhaustion_score:
                best_sig = sig

        return best_sig
