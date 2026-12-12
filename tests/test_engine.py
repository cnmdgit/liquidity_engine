from __future__ import annotations

import json
import unittest
from pathlib import Path

from engine.executor import CostModel, DualLayerExecutor
from engine.exit_manager import DynamicExitManager
from engine.liquidation import RollingLiquidationProfile
from engine.models import Bar, ExitReason, LiqZone, LiquiditySignal, OrderState, PendingOrder, Position, Side
from engine.signals import SignalGenerator

CFG = json.loads((Path(__file__).resolve().parents[1] / "config.json").read_text(encoding="utf-8"))


def make_bar(
    ts: int,
    o: float,
    h: float,
    l: float,
    c: float,
    vol: float = 100.0,
    taker_ratio: float = 0.5,
    oi: float = 1_000_000.0,
) -> Bar:
    return Bar(
        ts=ts,
        open=o,
        high=h,
        low=l,
        close=c,
        volume=vol,
        quote_volume=vol * c,
        taker_buy_volume=vol * taker_ratio,
        oi=oi,
    )


class TestLiquidityEngine(unittest.TestCase):
    def test_no_addon_invariant_enforced(self) -> None:
        bad_exec_cfg = dict(CFG["execution"], allow_addon=True)
        with self.assertRaises(ValueError):
            DualLayerExecutor(bad_exec_cfg, CFG["universe"], CostModel(CFG["costs"]))

    def test_correlation_guard_blocks_same_side_btc_eth(self) -> None:
        ex = DualLayerExecutor(CFG["execution"], CFG["universe"], CostModel(CFG["costs"]))
        btc_pos = Position(
            signal_id="s1",
            symbol="BTCUSDT",
            side=Side.SHORT,
            open_ts=0,
            entry_price=60000.0,
            notional=100000.0,
            initial_sl=61000.0,
            current_sl=61000.0,
            tp_price=58200.0,
            is_breakeven_protected=False,
        )
        eth_sig = LiquiditySignal(
            signal_id="s2",
            symbol="ETHUSDT",
            side=Side.SHORT,
            created_ts=300_000,
            expire_ts=300_000 + 4 * 3_600_000,
            zone_low=1990.0,
            zone_high=2010.0,
            sl_price=2040.0,
            tp_price=1930.0,
            exhaustion_score=80.0,
            liq_score=120.0,
            sweep_extreme=2030.0,
        )
        ok, reason = ex.can_accept_signal(eth_sig, {"BTCUSDT": btc_pos}, {})
        self.assertFalse(ok)
        self.assertIn("CORR_GUARD", reason)

        # Once BTC position is breakeven protected, ETH same-side is allowed
        btc_pos.is_breakeven_protected = True
        ok2, _ = ex.can_accept_signal(eth_sig, {"BTCUSDT": btc_pos}, {})
        self.assertTrue(ok2)

    def test_40_60_dual_layer_execution_and_limit_fill(self) -> None:
        ex = DualLayerExecutor(CFG["execution"], CFG["universe"], CostModel(CFG["costs"]))
        sig = LiquiditySignal(
            signal_id="s3",
            symbol="BTCUSDT",
            side=Side.SHORT,
            created_ts=0,
            expire_ts=4 * 3_600_000,
            zone_low=59500.0,
            zone_high=60000.0,
            sl_price=61000.0,
            tp_price=57500.0,
            exhaustion_score=82.0,
            liq_score=130.0,
            sweep_extreme=60500.0,
        )
        order = PendingOrder(signal=sig, target_notional=100000.0)

        # Bar 1 opens inside unfavorable part of SHORT zone (59600) -> 40% market fill, 60% limit at mid 59750
        bar1 = make_bar(300_000, 59600.0, 59680.0, 59520.0, 59620.0)
        pos = ex.step_pending_order(order, bar1, atr=200.0)
        self.assertIsNotNone(pos)
        assert pos is not None
        self.assertAlmostEqual(pos.filled_ratio, 0.40, places=3)
        self.assertAlmostEqual(pos.resting_limit_price or 0.0, 59750.0, places=2)
        self.assertEqual(pos.addon_count, 0)

        # Bar 2 penetrates 59750 -> 60% maker limit fills, reaching 100%
        bar2 = make_bar(600_000, 59620.0, 59820.0, 59580.0, 59650.0)
        filled_2nd = ex.step_second_layer_fill(pos, bar2, atr=200.0)
        self.assertTrue(filled_2nd)
        self.assertAlmostEqual(pos.filled_ratio, 1.0, places=3)
        self.assertAlmostEqual(pos.notional, 100000.0, places=2)
        self.assertGreater(pos.entry_fee, 0.0)

    def test_pessimistic_sl_priority_over_tp(self) -> None:
        mgr = DynamicExitManager(CFG["exit"])
        pos = Position(
            signal_id="s4",
            symbol="BTCUSDT",
            side=Side.SHORT,
            open_ts=0,
            entry_price=60000.0,
            notional=50000.0,
            initial_sl=61000.0,
            current_sl=61000.0,
            tp_price=58200.0,
        )
        # Wild bar hits BOTH SL (61200) and TP (58000): SL must win!
        wild_bar = make_bar(300_000, 60000.0, 61200.0, 58000.0, 58500.0)
        res = mgr.evaluate(pos, wild_bar, [wild_bar], atr_15m=300.0)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res[0], ExitReason.STOP_LOSS)

    def test_breakeven_and_early_swing_lock(self) -> None:
        mgr = DynamicExitManager(CFG["exit"])
        pos = Position(
            signal_id="s5",
            symbol="ETHUSDT",
            side=Side.SHORT,
            open_ts=0,
            entry_price=2000.0,
            notional=50000.0,
            initial_sl=2040.0,
            current_sl=2040.0,
            tp_price=1928.0,
        )
        # Move down by 1.50R (60 pts -> 1940) with strong lower wick + positive CVD -> EARLY_SWING_LOCK
        b1 = make_bar(300_000, 1995.0, 1996.0, 1944.0, 1946.0, taker_ratio=0.45)
        b2 = make_bar(600_000, 1946.0, 1948.0, 1928.0, 1940.0, taker_ratio=0.62)  # lower wick > 0.5, cvd > 0
        res = mgr.evaluate(pos, b2, [b1, b2], atr_15m=10.0)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res[0], ExitReason.EARLY_SWING_LOCK)

    def test_v3_partial_tp1_then_breakeven(self) -> None:
        mgr = DynamicExitManager(CFG["exit"])
        pos = Position(
            signal_id="s_tp1",
            symbol="BTCUSDT",
            side=Side.SHORT,
            open_ts=0,
            entry_price=50000.0,
            notional=100000.0,
            initial_sl=51000.0,
            current_sl=51000.0,
            tp_price=47400.0,
        )
        # TP1 at 0.70R = 49300 -> penetrated -> closes 60% and moves SL to breakeven
        b1 = make_bar(300_000, 49500.0, 49600.0, 49200.0, 49350.0)
        self.assertIsNone(mgr.evaluate(pos, b1, [b1], atr_15m=200.0))
        p_tp1 = mgr.check_partial_tp1(pos, b1)
        self.assertIsNotNone(p_tp1)
        assert p_tp1 is not None
        self.assertAlmostEqual(p_tp1[0], 49300.0, places=2)
        self.assertAlmostEqual(p_tp1[1], 0.60, places=2)
        self.assertTrue(pos.tp1_taken)
        self.assertTrue(pos.is_breakeven_protected)
        self.assertLess(pos.current_sl, pos.entry_price)

        # Price bounces back to entry -> remaining 50% exits with TP1_THEN_BE
        b2 = make_bar(600_000, 49000.0, 50100.0, 48950.0, 50050.0)
        res = mgr.evaluate(pos, b2, [b1, b2], atr_15m=200.0)
        self.assertIsNotNone(res)
        assert res is not None
        self.assertEqual(res[0], ExitReason.TP1_THEN_BE)

    def test_signal_exhaustion_and_kill_switch(self) -> None:
        gen = SignalGenerator(CFG["signal"])
        zone = LiqZone(
            symbol="BTCUSDT",
            side="SHORT_LIQ",
            price_low=60400.0,
            price_high=60600.0,
            center_price=60500.0,
            liq_score=140.0,
            has_structure_confluence=True,
        )
        # Build 22 calm bars then a sweep-and-exhaustion bar with OI drop and weak taker ratio
        bars = [make_bar(i * 300_000, 60000, 60120, 59900, 60020, vol=100, taker_ratio=0.50, oi=1_000_000) for i in range(22)]
        bars.append(make_bar(22 * 300_000, 60020, 60580, 60010, 60350, vol=220, taker_ratio=0.55, oi=998_000))
        bars.append(make_bar(23 * 300_000, 60350, 60620, 60200, 60240, vol=250, taker_ratio=0.42, oi=992_000))

        sig = gen.evaluate("BTCUSDT", bars, [zone], signal_seq=1)
        self.assertIsNotNone(sig)
        assert sig is not None
        self.assertEqual(sig.side, Side.SHORT)
        self.assertGreaterEqual(sig.exhaustion_score, 70.0)

        # Now test kill switch: massive 15m breakout body + surging OI -> must reject fade
        bars_breakout = [make_bar(i * 300_000, 60000, 60080, 59920, 60010, vol=100, taker_ratio=0.50, oi=1_000_000) for i in range(21)]
        bars_breakout.append(make_bar(21 * 300_000, 60010, 60300, 60000, 60280, vol=300, taker_ratio=0.68, oi=1_005_000))
        bars_breakout.append(make_bar(22 * 300_000, 60280, 60600, 60250, 60560, vol=350, taker_ratio=0.72, oi=1_012_000))
        bars_breakout.append(make_bar(23 * 300_000, 60560, 60900, 60520, 60850, vol=400, taker_ratio=0.70, oi=1_020_000))
        sig_killed = gen.evaluate("BTCUSDT", bars_breakout, [zone], signal_seq=2)
        self.assertIsNone(sig_killed)

    def test_rolling_liquidation_profile_generates_zones(self) -> None:
        model = RollingLiquidationProfile(CFG["liquidation_model"])
        # Build 72 1h bars clustered around 60000 with growing OI
        b1h = [
            make_bar(i * 3_600_000, 59900, 60150, 59850, 60000, vol=500, taker_ratio=0.5, oi=1_000_000 + i * 50_000)
            for i in range(72)
        ]
        b4h = [
            make_bar(i * 14_400_000, 59900, 60200, 59800, 60000, vol=2000, taker_ratio=0.5, oi=1_000_000)
            for i in range(18)
        ]
        zones = model.estimate_zones("BTCUSDT", b1h, b4h, current_price=60000.0)
        self.assertTrue(len(zones) > 0)
        self.assertTrue(all(z.liq_score >= 150.0 for z in zones))

    def test_htf_bias_gate_blocks_counter_trend_long(self) -> None:
        gen = SignalGenerator(CFG["signal"])
        long_zone = LiqZone(
            symbol="SOLUSDT",
            side="LONG_LIQ",
            price_low=58.0,
            price_high=58.5,
            center_price=58.2,
            liq_score=160.0,
            has_structure_confluence=True,
        )
        # Clear 4H downtrend (70 bars trending down from 80 -> 58)
        bars_4h_bear = [
            make_bar(i * 14_400_000, 80 - i * 0.3, 80.5 - i * 0.3, 79.5 - i * 0.3, 79.8 - i * 0.3)
            for i in range(70)
        ]
        bars_5m = [make_bar(i * 300_000, 59.0, 59.2, 58.8, 59.0, vol=100, taker_ratio=0.5, oi=1_000_000) for i in range(22)]
        bars_5m.append(make_bar(22 * 300_000, 59.0, 59.0, 58.1, 58.6, vol=250, taker_ratio=0.56, oi=992_000))
        bars_5m.append(make_bar(23 * 300_000, 58.6, 58.9, 57.9, 58.7, vol=260, taker_ratio=0.60, oi=990_000))

        # Blocked when 4H is BEAR
        self.assertIsNone(gen.evaluate("SOLUSDT", bars_5m, [long_zone], signal_seq=1, bars_4h=bars_4h_bear))
        # Allowed when 4H is RANGE (empty/neutral)
        self.assertIsNotNone(gen.evaluate("SOLUSDT", bars_5m, [long_zone], signal_seq=2, bars_4h=[]))

    def _partial_short_pos(self) -> Position:
        # Short zone 56.3-57.2 (mid 56.75), SL 58.55 -> planned risk = 100k * 1.8/56.75
        return Position(
            signal_id="c1", symbol="SOLUSDT", side=Side.SHORT, open_ts=0,
            entry_price=56.48, notional=40_000.0, initial_sl=58.55, current_sl=58.55, tp_price=52.40,
            resting_limit_price=56.75, resting_limit_notional=60_000.0, expire_ts=4 * 3_600_000,
            zone_low=56.30, zone_high=57.20, target_notional=100_000.0, filled_ratio=0.4,
        )

    def test_breakout_chase_never_exceeds_planned_risk(self) -> None:
        ex = DualLayerExecutor(CFG["execution"], CFG["universe"], CostModel(CFG["costs"]))
        pos = self._partial_short_pos()
        planned = ex.planned_risk_usd(pos)
        # Price crashes far below zone in one bar -> chase at close 53.10
        bar = make_bar(300_000, 56.30, 56.30, 52.00, 53.10)
        ex.step_second_layer_fill(pos, bar, atr=0.3)
        self.assertLessEqual(ex.current_risk_usd(pos), planned * 1.01)
        self.assertLess(pos.notional, 100_000.0)
        self.assertEqual(pos.resting_limit_notional, 0.0)

    def test_moderate_chase_fills_and_marks_market_fill_bar(self) -> None:
        ex = DualLayerExecutor(CFG["execution"], CFG["universe"], CostModel(CFG["costs"]))
        pos = self._partial_short_pos()
        bar = make_bar(300_000, 56.40, 56.45, 56.10, 56.20)  # closes just below zone
        self.assertTrue(ex.step_second_layer_fill(pos, bar, atr=0.3))
        self.assertEqual(pos.last_market_fill_ts, bar.ts)
        self.assertGreater(pos.notional, 40_000.0)
        self.assertLessEqual(ex.current_risk_usd(pos), ex.planned_risk_usd(pos) * 1.01)

    def test_full_tp_records_peak_r(self) -> None:
        mgr = DynamicExitManager(CFG["exit"])
        pos = Position(
            signal_id="p1", symbol="BTCUSDT", side=Side.SHORT, open_ts=0,
            entry_price=100.0, notional=10_000.0, initial_sl=102.0, current_sl=102.0, tp_price=95.2,
        )
        dec = mgr.evaluate(pos, make_bar(300_000, 99.0, 99.5, 95.0, 95.5), [], atr_15m=0.5)
        self.assertEqual(dec[0], ExitReason.FULL_TP)
        self.assertGreater(pos.peak_r, 2.0)


if __name__ == "__main__":
    unittest.main()
