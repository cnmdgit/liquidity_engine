from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import requests

from .data_loader import BinancePublicDataLoader
from .executor import CostModel, DualLayerExecutor
from .exit_manager import DynamicExitManager
from .liquidation import RollingLiquidationProfile
from .models import (
    ExitReason,
    LiquiditySignal,
    OrderState,
    PendingOrder,
    Position,
    Side,
    TradeRecord,
)
from .signals import SignalGenerator, classify_htf_bias, compute_15m_atr_from_5m


class PaperMonitor:
    """
    Real-time CH-01 Liquidity Signal Monitor + Paper Trading Engine
    with persistent JSON state and optional Discord / generic Webhook alerts.
    """

    def __init__(self, cfg: Dict, base_dir: Path) -> None:
        self.cfg = cfg
        self.base_dir = base_dir
        self.symbols: List[str] = list(cfg["universe"]["symbols"])
        self.loader = BinancePublicDataLoader(cache_dir=base_dir / "data_cache")
        self.cost_model = CostModel(cfg["costs"])
        self.liq_model = RollingLiquidationProfile(cfg["liquidation_model"])
        self.sig_gen = SignalGenerator(cfg["signal"])
        self.executor = DualLayerExecutor(cfg["execution"], cfg["universe"], self.cost_model)
        self.exit_mgr = DynamicExitManager(cfg["exit"])

        pm_cfg = cfg.get("paper_monitor", {})
        self.poll_interval: int = int(pm_cfg.get("poll_interval_seconds", 60))
        self.webhook_url: str = str(pm_cfg.get("webhook_url", "")).strip()
        self.state_path: Path = base_dir / pm_cfg.get("state_file", "state/paper_state.json")
        self.state_path.parent.mkdir(parents=True, exist_ok=True)

        self.equity: float = float(cfg["execution"].get("initial_equity", 100000.0))
        self.initial_equity: float = self.equity
        self.signal_seq: int = 0
        self.active_positions: Dict[str, Position] = {}
        self.pending_orders: Dict[str, PendingOrder] = {}
        self.closed_trades: List[Dict] = []
        self.event_log: List[Dict] = []
        self.latest_radar: Dict[str, Dict] = {}
        self._load_state()

    def _load_state(self) -> None:
        if not self.state_path.exists():
            return
        data = json.loads(self.state_path.read_text(encoding="utf-8"))
        self.equity = float(data.get("equity", self.equity))
        self.initial_equity = float(data.get("initial_equity", self.initial_equity))
        self.signal_seq = int(data.get("signal_seq", 0))
        self.closed_trades = list(data.get("closed_trades", []))
        self.event_log = list(data.get("event_log", []))
        self.latest_radar = dict(data.get("latest_radar", {}))

        for sym, p in data.get("active_positions", {}).items():
            p["side"] = Side(p["side"])
            self.active_positions[sym] = Position(**p)

        for sym, o in data.get("pending_orders", {}).items():
            s = o["signal"]
            s["side"] = Side(s["side"])
            o["signal"] = LiquiditySignal(**s)
            o["state"] = OrderState(o["state"])
            self.pending_orders[sym] = PendingOrder(**o)

    def _save_state(self) -> None:
        def ser_pos(p: Position) -> Dict:
            d = dict(p.__dict__)
            d["side"] = p.side.value
            return d

        def ser_order(o: PendingOrder) -> Dict:
            d = dict(o.__dict__)
            s = dict(o.signal.__dict__)
            s["side"] = o.signal.side.value
            d["signal"] = s
            d["state"] = o.state.value
            return d

        payload = {
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "initial_equity": round(self.initial_equity, 2),
            "equity": round(self.equity, 2),
            "signal_seq": self.signal_seq,
            "active_positions": {k: ser_pos(v) for k, v in self.active_positions.items()},
            "pending_orders": {k: ser_order(v) for k, v in self.pending_orders.items()},
            "closed_trades": self.closed_trades[-200:],
            "event_log": self.event_log[-80:],
            "latest_radar": self.latest_radar,
        }
        self.state_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    def notify(self, title: str, message: str) -> None:
        ts_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{ts_str}] [{title}] {message}")
        self.event_log.append({"time": ts_str, "type": title, "message": message})
        if len(self.event_log) > 100:
            self.event_log = self.event_log[-100:]
        if not self.webhook_url:
            return
        try:
            requests.post(
                self.webhook_url,
                json={"content": f"**[{title}]** ({ts_str})\n{message}"},
                timeout=8,
            )
        except Exception as exc:
            print(f"[WEBHOOK_WARN] failed to send webhook: {exc}")

    def run_once(self) -> None:
        for sym in self.symbols:
            try:
                b5, b1h, b4h, mark_price = self.loader.fetch_live_snapshot(
                    sym, lookback_days=self.liq_model.lookback_days
                )
            except Exception as exc:
                print(f"[WARN] {sym} snapshot fetch failed: {exc}")
                continue

            if len(b5) < 25 or len(b1h) < 24:
                continue

            # Exclude currently forming 5m/1h/4h bar from signal evaluation
            closed_5m = b5[:-1]
            closed_1h = b1h[:-1]
            closed_4h = b4h[:-1]
            latest_bar = closed_5m[-1]
            atr_15m = compute_15m_atr_from_5m(closed_5m[-60:])
            htf_bias = classify_htf_bias(closed_4h)
            zones = self.liq_model.estimate_zones(sym, closed_1h, closed_4h, current_price=mark_price)

            status_label = (
                "IN_POSITION" if sym in self.active_positions
                else ("PENDING_ORDER" if sym in self.pending_orders else ("HUNTING" if zones else "WAIT_CASH"))
            )
            self.latest_radar[sym] = {
                "symbol": sym,
                "mark_price": round(mark_price, 4),
                "htf_bias": htf_bias,
                "status": status_label,
                "atr_15m": round(atr_15m, 4),
                "oi_usdt": round(latest_bar.oi, 2),
                "zones": [
                    {
                        "side": z.side,
                        "price_low": round(z.price_low, 4),
                        "price_high": round(z.price_high, 4),
                        "center": round(z.center_price, 4),
                        "liq_score": z.liq_score,
                        "bucket": z.bucket,
                        "confluence": z.has_structure_confluence,
                    }
                    for z in zones[:4]
                ],
                "updated_at": datetime.now().strftime("%H:%M:%S"),
            }

            # 1. Manage open position
            if sym in self.active_positions:
                pos = self.active_positions[sym]
                filled_2nd = self.executor.step_second_layer_fill(pos, latest_bar, atr_15m)
                if filled_2nd:
                    self.notify(
                        "FILL_DONE",
                        f"{sym} {pos.side.value} 双层建仓完成({pos.filled_ratio*100:.0f}%) | 均价={pos.entry_price:.4f} | 名义=${pos.notional:,.0f}",
                    )
                # A bar-close market fill must not be checked against the same bar's high/low
                skip_exit = pos.last_market_fill_ts == latest_bar.ts
                exit_dec = None if skip_exit else self.exit_mgr.evaluate(pos, latest_bar, closed_5m[-5:], atr_15m)
                if skip_exit:
                    pass
                elif exit_dec is not None:
                    reason, ref_px, is_limit = exit_dec
                    self._finalize_paper_exit(pos, reason, ref_px, is_limit, latest_bar, atr_15m)
                else:
                    p_tp1 = self.exit_mgr.check_partial_tp1(pos, latest_bar)
                    if p_tp1 is not None:
                        tp1_px, ratio = p_tp1
                        close_notional = pos.notional * ratio
                        px, fee, slip = self.cost_model.limit_fill(tp1_px, close_notional)
                        ret = (
                            (px - pos.entry_price) / pos.entry_price
                            if pos.side == Side.LONG
                            else (pos.entry_price - px) / pos.entry_price
                        )
                        pos.realized_partial_gross += close_notional * ret
                        pos.realized_partial_fee += fee
                        pos.realized_partial_slippage += slip
                        pos.notional -= close_notional
                        self.notify(
                            "TP1_LOCK_50%",
                            f"{sym} {pos.side.value} TP1 限价平50% @ {px:.4f} | 锁盈={close_notional*ret - fee:+.2f} U | 剩余50%推保本 SL={pos.current_sl:.4f}",
                        )
                continue

            # 2. Step pending order
            if sym in self.pending_orders:
                order = self.pending_orders[sym]
                new_pos = self.executor.step_pending_order(order, latest_bar, atr_15m)
                if order.state == OrderState.EXPIRED:
                    self.notify("ORDER_EXPIRED", f"{sym} {order.signal.side.value} 挂单超时/失效已撤销")
                    del self.pending_orders[sym]
                elif new_pos is not None:
                    self.active_positions[sym] = new_pos
                    del self.pending_orders[sym]
                    self.notify(
                        "OPEN_40%",
                        f"{sym} {new_pos.side.value} 首仓40%成交 @ {new_pos.entry_price:.4f} | "
                        f"剩余60%限价 @ {new_pos.resting_limit_price} | SL={new_pos.current_sl} | TP={new_pos.tp_price}",
                    )
                continue

            # 3. Scan for new signal (reuse already-computed zones)
            if not zones:
                continue

            sig = self.sig_gen.evaluate(sym, closed_5m[-60:], zones, self.signal_seq + 1, bars_4h=closed_4h)
            if sig is None:
                continue

            ok, reject_reason = self.executor.can_accept_signal(
                sig, self.active_positions, self.pending_orders
            )
            if not ok:
                print(f"[SKIP] {sym} {sig.side.value} rejected: {reject_reason}")
                continue

            self.signal_seq += 1
            target_notional = self.executor.calc_target_notional(self.equity, sig)
            self.pending_orders[sym] = PendingOrder(signal=sig, target_notional=target_notional)
            self.notify(
                "NEW_SIGNAL",
                f"{sym} {sig.side.value} | 区间 [{sig.zone_low} ~ {sig.zone_high}] | "
                f"SL={sig.sl_price} | TP={sig.tp_price} | 清算分={sig.liq_score} | 衰竭分={sig.exhaustion_score} | "
                f"目标名义=${target_notional:,.0f} | 原因={', '.join(sig.reasons)}",
            )

        self._save_state()

    def _finalize_paper_exit(
        self,
        pos: Position,
        reason: ExitReason,
        ref_px: float,
        is_limit: bool,
        bar,
        atr_15m: float,
    ) -> None:
        if is_limit:
            exec_px, exit_fee, exit_slip = self.cost_model.limit_fill(ref_px, pos.notional)
        else:
            exec_px, exit_fee, exit_slip = self.cost_model.market_fill(
                pos.side, ref_px, pos.notional, is_exit=True, bar_range=bar.range_size, atr=atr_15m
            )
        ret = (
            (exec_px - pos.entry_price) / pos.entry_price
            if pos.side == Side.LONG
            else (pos.entry_price - exec_px) / pos.entry_price
        )
        gross = pos.realized_partial_gross + pos.notional * ret
        fee = pos.entry_fee + pos.realized_partial_fee + exit_fee
        net = gross - fee - pos.funding_paid
        self.equity += net

        rec = {
            "signal_id": pos.signal_id,
            "symbol": pos.symbol,
            "side": pos.side.value,
            "entry": round(pos.entry_price, 6),
            "exit": round(exec_px, 6),
            "notional": round(max(pos.peak_notional, pos.notional), 2),
            "reason": reason.value,
            "net_pnl": round(net, 2),
            "fee": round(fee, 2),
            "slippage": round(pos.entry_slippage + pos.realized_partial_slippage + exit_slip, 2),
            "closed_utc": datetime.now(timezone.utc).isoformat(),
        }
        self.closed_trades.append(rec)
        del self.active_positions[pos.symbol]
        self.notify(
            f"CLOSE_{reason.value}",
            f"{pos.symbol} {pos.side.value} @ {exec_px:.4f} | 净盈亏={net:+.2f} U (含手续费 {fee:.2f} U) | 当前净值={self.equity:,.2f} U",
        )

    def run_forever(self) -> None:
        self.notify("PAPER_START", f"CH-01 实时纸盘启动 | 监控池={self.symbols} | 净值=${self.equity:,.2f}")
        while True:
            self.run_once()
            time.sleep(self.poll_interval)
