from __future__ import annotations

import unittest

from hub_server import (
    inject_embed_fetch_rewriter,
    normalize_astra,
    normalize_ch01,
    normalize_us_gex,
)


class TestUnifiedHub(unittest.TestCase):
    def test_normalize_all_three_engines(self) -> None:
        ch01 = normalize_ch01(
            {
                "meta": {"last_scan_utc": "2026-12-17T08:00:00Z", "symbols": ["BTCUSDT", "ETHUSDT"]},
                "kpi": {"initial_equity": 100000, "equity": 103500, "total_net_pnl": 3500, "total_trades": 10, "wins": 6, "losses": 3, "win_rate_pct": 60.0, "profit_factor": 1.8},
                "active_positions": [{"symbol": "ETHUSDT", "side": "SHORT", "entry_price": 3000, "mark_price": 2950, "notional": 50000, "current_sl": 3060, "tp_price": 2850, "unrealized_pnl": 800, "unrealized_r": 0.8, "filled_ratio": 100, "tp1_taken": True}],
                "pending_orders": [],
                "closed_trades": [{"symbol": "SOLUSDT", "side": "SHORT", "entry": 150.25, "exit": 145.1, "notional": 40000, "reason": "FULL_TP", "net_pnl": 1200, "closed_utc": "2026-12-17T08:00:00+00:00"}],
            },
            {"name": "CH-01", "badge": "CRYPTO"},
        )
        self.assertEqual(ch01["mtm_equity"], 104300.0)
        self.assertEqual(ch01["active_count"], 1)
        self.assertEqual(len(ch01["trades"]), 1)
        self.assertEqual(ch01["trades"][0]["entry_price"], 150.25)
        self.assertEqual(ch01["trades"][0]["exit_price"], 145.1)
        self.assertEqual(ch01["trades"][0]["exit_reason"], "FULL_TP")
        self.assertIsNone(ch01["trades"][0]["r_multiple"])

        gex = normalize_us_gex(
            {
                "last_scan_utc": "2026-12-17T08:00:00Z",
                "equity": 101000,
                "initial_equity": 100000,
                "session": {"phase": "PRE_MARKET", "is_half_day": False},
                "stats": {"total_trades": 2, "wins": 2, "losses": 0, "win_rate_pct": 100.0, "profit_factor": 99.0, "net_pnl": 1000},
                "active_positions": [],
                "pending_orders": [],
                "closed_trades": [],
            },
            {"name": "US-GEX", "badge": "US"},
        )
        self.assertEqual(gex["mtm_equity"], 101000.0)
        self.assertIn("PRE_MARKET", gex["sub_status"])

        astra = normalize_astra(
            {
                "last_scan_utc": "2026-12-17T08:00:00Z",
                "profiles": [
                    {
                        "profile_id": "astra_2h_4h", "label": "2h/4h", "main_tf": "2h", "htf_tf": "4h",
                        "initial_equity": 100000, "realized_equity": 102000, "unrealized_pnl": 500, "return_pct": 2.5,
                        "active_positions": [{"symbol": "LINKUSDT", "side": "SHORT", "entry_price": 15, "mark_price": 14.5, "remaining_qty": 1000, "current_sl": 15.5, "t2_price": 13.5, "unrealized_pnl": 500, "unrealized_r": 0.9}],
                        "closed_trades": [{"symbol": "BTCUSDT", "side": "SHORT", "entry_price": 90000, "exit_price": 88000, "notional": 30000, "exit_reason": "T2", "net_pnl": 2000, "r_multiple": 2.0, "close_ts": 1797500100000}],
                    }
                ],
            },
            {"name": "Astra", "badge": "TREND"},
        )
        self.assertEqual(astra["mtm_equity"], 102500.0)
        self.assertEqual(astra["active_count"], 1)
        self.assertEqual(astra["wins"], 1)

    def test_embed_fetch_rewriter(self) -> None:
        html = "<html><head><title>X</title></head><body>ok</body></html>"
        out = inject_embed_fetch_rewriter(html, "ch01")
        self.assertIn("/embed/ch01", out)
        self.assertIn("window.fetch", out)


if __name__ == "__main__":
    unittest.main()
