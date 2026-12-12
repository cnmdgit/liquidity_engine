from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Tuple

from engine.backtester import BacktestResult, PortfolioBacktester
from engine.data_loader import BinancePublicDataLoader


def print_report(res: BacktestResult, days: int, symbols: list[str]) -> None:
    print("=" * 72)
    print(f"CH-01 LIQUIDITY ENGINE BACKTEST REPORT ({days}D | {', '.join(symbols)})")
    print("=" * 72)
    print(f"Initial Equity   : ${res.initial_equity:,.2f}")
    print(f"Final Equity     : ${res.final_equity:,.2f}  ({res.total_return_pct:+.2f}%)")
    print(f"Max Drawdown     : {res.max_drawdown_pct:.2f}%")
    print(f"Total Trades     : {res.total_trades}  ({res.wins}W / {res.breakevens}BE / {res.losses}L)")
    print(f"Win Rate         : {res.win_rate_pct:.2f}%   | Profit Factor: {res.profit_factor:.2f} | Avg R: {res.avg_r:+.3f}R")
    print("-" * 72)
    print(f"Gross PnL        : ${res.total_gross_pnl:+,.2f}")
    print(f"Total Fees       : -${res.total_fee_cost:,.2f}")
    print(f"Est. Slippage    : -${res.total_slippage_cost:,.2f}  (already embedded in fill prices)")
    print(f"Funding Cost     : ${-res.total_funding_cost:+,.2f}")
    print(f"Net Realized PnL : ${res.total_net_pnl:+,.2f}")
    print("-" * 72)
    print("Exit Attribution:")
    for reason, stats in sorted(res.exit_attribution.items(), key=lambda x: -x[1]["count"]):
        print(f"  {reason:<20s} | {int(stats['count']):>3d} trades | Net PnL: ${stats['net_pnl']:+10,.2f}")
    print("-" * 72)
    print("By Symbol:")
    for sym, stats in sorted(res.symbol_breakdown.items()):
        wr = (stats["wins"] / stats["count"] * 100.0) if stats["count"] else 0.0
        print(f"  {sym:<10s} | {int(stats['count']):>3d} trades | WR: {wr:5.1f}% | Net PnL: ${stats['net_pnl']:+10,.2f}")
    print("-" * 72)
    print("By Side:")
    for side, stats in sorted(res.side_breakdown.items()):
        wr = (stats["wins"] / stats["count"] * 100.0) if stats["count"] else 0.0
        print(f"  {side:<10s} | {int(stats['count']):>3d} trades | WR: {wr:5.1f}% | Net PnL: ${stats['net_pnl']:+10,.2f}")

    if res.trades:
        print("-" * 72)
        print("Last 10 Trades:")
        for t in res.trades[-10:]:
            dt = datetime.fromtimestamp(t.open_ts / 1000, tz=timezone.utc).strftime("%m-%d %H:%M")
            print(
                f"  {dt} {t.symbol:<8s} {t.side.value:<5s} "
                f"{t.entry_price:>9.2f} -> {t.exit_price:>9.2f} | "
                f"fill={int(t.filled_ratio*100):>3d}% | {t.hold_hours:4.1f}h | "
                f"{t.exit_reason.value:<16s} | {t.r_multiple:+.2f}R | ${t.net_pnl:+8.2f}"
            )
    print("=" * 72)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CH-01 Liquidity Engine historical backtest.")
    parser.add_argument("--config", default="config.json", help="Path to config.json")
    parser.add_argument("--days", type=int, default=25, help="Backtest days (<=28 for full Binance OI hist)")
    parser.add_argument("--symbols", nargs="*", default=None, help="Override symbols list")
    parser.add_argument("--no-cache", action="store_true", help="Ignore local data cache")
    parser.add_argument("--save-json", default="", help="Optional output path for JSON results")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = base_dir / cfg_path
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    symbols = args.symbols if args.symbols else cfg["universe"]["symbols"]
    loader = BinancePublicDataLoader(cache_dir=base_dir / "data_cache")

    datasets: Dict[str, Tuple] = {}
    for sym in symbols:
        print(f"[DATA] Loading {sym} ({args.days}D + 7D warmup)...")
        b5, b1h, b4h = loader.load_aligned_dataset(sym, days=args.days, use_cache=not args.no_cache)
        print(f"       -> 5m={len(b5)}, 1h={len(b1h)}, 4h={len(b4h)}, oi_5m_nonzero={sum(1 for b in b5 if b.oi > 0)}")
        datasets[sym] = (b5, b1h, b4h)

    bt = PortfolioBacktester(cfg)
    result = bt.run(datasets)
    print_report(result, args.days, symbols)

    if args.save_json:
        out_path = Path(args.save_json)
        if not out_path.is_absolute():
            out_path = base_dir / out_path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "summary": {
                "initial_equity": result.initial_equity,
                "final_equity": result.final_equity,
                "total_return_pct": result.total_return_pct,
                "max_drawdown_pct": result.max_drawdown_pct,
                "total_trades": result.total_trades,
                "wins": result.wins,
                "breakevens": result.breakevens,
                "losses": result.losses,
                "win_rate_pct": result.win_rate_pct,
                "profit_factor": result.profit_factor,
                "avg_r": result.avg_r,
                "total_fee_cost": result.total_fee_cost,
                "total_slippage_cost": result.total_slippage_cost,
                "total_funding_cost": result.total_funding_cost,
                "total_net_pnl": result.total_net_pnl,
            },
            "exit_attribution": result.exit_attribution,
            "symbol_breakdown": result.symbol_breakdown,
            "side_breakdown": result.side_breakdown,
            "trades": [
                {
                    **t.__dict__,
                    "side": t.side.value,
                    "exit_reason": t.exit_reason.value,
                }
                for t in result.trades
            ],
        }
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[SAVED] Report written to {out_path}")


if __name__ == "__main__":
    main()
