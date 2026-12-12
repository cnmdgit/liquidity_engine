from __future__ import annotations

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .models import Bar, LiqZone


class RollingLiquidationProfile:
    """
    Zero-lookahead 7-day rolling liquidation cluster estimator.
    Uses strictly past [t - lookback_days, t) 1h bars (OI delta + quote volume)
    and untouched 4H swing highs/lows (BSL/SSL) to reconstruct relative liquidation intensity.
    """

    def __init__(self, cfg: Dict) -> None:
        self.lookback_days: int = int(cfg.get("lookback_days", 7))
        self.price_bin_pct: float = float(cfg.get("price_bin_pct", 0.0025))
        self.leverages: List[float] = [float(x) for x in cfg.get("leverages", [10, 20, 25, 50])]
        self.weights: List[float] = [float(x) for x in cfg.get("leverage_weights", [0.20, 0.35, 0.30, 0.15])]
        self.mmr: float = float(cfg.get("mmr", 0.004))
        self.bsl_ssl_boost: float = float(cfg.get("bsl_ssl_boost", 1.35))
        self.scan_range_pct: float = float(cfg.get("scan_range_pct", 0.035))
        self.min_liq_score: float = float(cfg.get("min_liq_score", 80.0))

    @staticmethod
    def find_untouched_swings(bars_4h: Sequence[Bar], current_price: float) -> Tuple[List[float], List[float]]:
        """
        Identify untouched 4H swing highs (BSL above price) and swing lows (SSL below price).
        Only uses strictly closed past 4H bars.
        """
        bsl: List[float] = []
        ssl: List[float] = []
        n = len(bars_4h)
        if n < 5:
            return bsl, ssl

        for i in range(2, n - 2):
            h = bars_4h[i].high
            l = bars_4h[i].low
            is_swing_high = (
                h >= bars_4h[i - 1].high
                and h >= bars_4h[i - 2].high
                and h >= bars_4h[i + 1].high
                and h >= bars_4h[i + 2].high
            )
            if is_swing_high and h > current_price:
                # Untouched if no subsequent bar swept above h
                if all(bars_4h[j].high < h for j in range(i + 1, n)):
                    bsl.append(h)

            is_swing_low = (
                l <= bars_4h[i - 1].low
                and l <= bars_4h[i - 2].low
                and l <= bars_4h[i + 1].low
                and l <= bars_4h[i + 2].low
            )
            if is_swing_low and l < current_price:
                if all(bars_4h[j].low > l for j in range(i + 1, n)):
                    ssl.append(l)

        return bsl, ssl

    def estimate_zones(
        self,
        symbol: str,
        bars_1h_past: Sequence[Bar],
        bars_4h_past: Sequence[Bar],
        current_price: float,
    ) -> List[LiqZone]:
        """
        Build liquidation clusters within ±scan_range_pct around current_price.
        Returns zones with liq_score >= min_liq_score sorted by liq_score descending.
        """
        if len(bars_1h_past) < 24 or current_price <= 0:
            return []

        bin_size = current_price * self.price_bin_pct
        if bin_size <= 0:
            return []

        short_bins: Dict[int, float] = {}   # Above current_price (shorts get liquidated)
        long_bins: Dict[int, float] = {}    # Below current_price (longs get liquidated)

        # Exponential time decay so recent positioning weighs more than 7-day-old positioning
        total_bars = len(bars_1h_past)
        prev_oi = bars_1h_past[0].oi

        for idx, b in enumerate(bars_1h_past):
            age_ratio = (idx + 1) / total_bars
            decay = 0.4 + 0.6 * age_ratio

            # Anchor mass: prefer positive OI expansion, fallback to quote volume
            oi_delta = (b.oi - prev_oi) if (b.oi > 0 and prev_oi > 0) else 0.0
            prev_oi = b.oi if b.oi > 0 else prev_oi

            if oi_delta > 0:
                mass = (oi_delta + 0.15 * b.quote_volume) * decay
            else:
                mass = (0.20 * b.quote_volume) * decay

            if mass <= 0:
                continue

            # Representative entry anchor inside the 1h bar (typical price)
            anchor = (b.high + b.low + b.close) / 3.0
            # Directional bias from taker ratio (more longs opened on green taker dominance, vice versa)
            long_share = min(max(b.taker_buy_ratio, 0.30), 0.70)
            short_share = 1.0 - long_share

            for lev, w in zip(self.leverages, self.weights):
                liq_long = anchor * (1.0 - 1.0 / lev + self.mmr)
                liq_short = anchor * (1.0 + 1.0 / lev - self.mmr)

                if liq_short > current_price:
                    b_idx = int(math.floor(liq_short / bin_size))
                    short_bins[b_idx] = short_bins.get(b_idx, 0.0) + mass * w * short_share

                if liq_long < current_price:
                    b_idx = int(math.floor(liq_long / bin_size))
                    long_bins[b_idx] = long_bins.get(b_idx, 0.0) + mass * w * long_share

        # Structure confluence boost from untouched 4H BSL/SSL
        bsl_levels, ssl_levels = self.find_untouched_swings(bars_4h_past, current_price)
        bsl_bin_set = {int(math.floor(p / bin_size)) for p in bsl_levels}
        ssl_bin_set = {int(math.floor(p / bin_size)) for p in ssl_levels}

        confluence_short: Dict[int, bool] = {}
        for b_idx in list(short_bins.keys()):
            if any((b_idx + d) in bsl_bin_set for d in (-1, 0, 1)):
                short_bins[b_idx] *= self.bsl_ssl_boost
                confluence_short[b_idx] = True

        confluence_long: Dict[int, bool] = {}
        for b_idx in list(long_bins.keys()):
            if any((b_idx + d) in ssl_bin_set for d in (-1, 0, 1)):
                long_bins[b_idx] *= self.bsl_ssl_boost
                confluence_long[b_idx] = True

        # Restrict to scan window around current price
        min_px = current_price * (1.0 - self.scan_range_pct)
        max_px = current_price * (1.0 + self.scan_range_pct)

        all_vals = [
            v for k, v in short_bins.items() if current_price < (k + 0.5) * bin_size <= max_px
        ] + [
            v for k, v in long_bins.items() if min_px <= (k + 0.5) * bin_size < current_price
        ]
        if not all_vals:
            return []

        total_window_bins = max(int((2.0 * self.scan_range_pct) / self.price_bin_pct), 1)
        mean_val = float(sum(all_vals)) / total_window_bins
        if mean_val <= 0:
            return []

        # Map full-window average bin density -> 50.0 so HIGH >= 80 means >= 1.6x avg,
        # and EXTREME >= 150 means >= 3.0x avg (captures tightly concentrated clusters too).
        def build_clusters(
            bins_map: Dict[int, float],
            conf_map: Dict[int, bool],
            side_label: str,
            lo_bound: float,
            hi_bound: float,
        ) -> List[LiqZone]:
            scored: List[Tuple[int, float, bool]] = []
            for k, v in sorted(bins_map.items()):
                center = (k + 0.5) * bin_size
                if lo_bound <= center <= hi_bound:
                    score = (v / mean_val) * 50.0
                    if score >= self.min_liq_score:
                        scored.append((k, score, conf_map.get(k, False)))

            if not scored:
                return []

            # Merge contiguous hot bins into a single liquidation zone
            zones: List[LiqZone] = []
            group = [scored[0]]
            for item in scored[1:]:
                if item[0] <= group[-1][0] + 1:
                    group.append(item)
                else:
                    zones.append(self._group_to_zone(symbol, side_label, group, bin_size))
                    group = [item]
            zones.append(self._group_to_zone(symbol, side_label, group, bin_size))
            return zones

        zones = build_clusters(
            short_bins, confluence_short, "SHORT_LIQ", current_price, max_px
        ) + build_clusters(
            long_bins, confluence_long, "LONG_LIQ", min_px, current_price
        )
        zones.sort(key=lambda z: z.liq_score, reverse=True)
        return zones

    @staticmethod
    def _group_to_zone(
        symbol: str,
        side_label: str,
        group: List[Tuple[int, float, bool]],
        bin_size: float,
    ) -> LiqZone:
        lo = group[0][0] * bin_size
        hi = (group[-1][0] + 1) * bin_size
        peak_score = max(x[1] for x in group)
        total_w = sum(x[1] for x in group)
        weighted_center = sum(((x[0] + 0.5) * bin_size) * x[1] for x in group) / max(total_w, 1e-9)
        has_conf = any(x[2] for x in group)
        return LiqZone(
            symbol=symbol,
            side=side_label,
            price_low=lo,
            price_high=hi,
            center_price=weighted_center,
            liq_score=round(peak_score, 2),
            has_structure_confluence=has_conf,
        )
