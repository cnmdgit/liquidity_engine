from __future__ import annotations

import argparse
import json
import threading
import time
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict, List
from urllib.parse import parse_qs, urlparse

from engine.paper_monitor import PaperMonitor


class DashboardController:
    """Thread-safe controller bridging PaperMonitor, reports/, and the local Web UI."""

    def __init__(self, cfg: Dict, base_dir: Path, bg_poll: bool = True, poll_seconds: int = 60) -> None:
        self.cfg = cfg
        self.base_dir = base_dir
        self.reports_dir = base_dir / "reports"
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        self.monitor = PaperMonitor(cfg, base_dir=base_dir)
        self._lock = threading.Lock()
        self.is_scanning = False
        self.last_scan_error = ""
        self.last_scan_utc = ""
        self.poll_seconds = poll_seconds
        self._stop_event = threading.Event()

        if bg_poll:
            t = threading.Thread(target=self._poll_loop, daemon=True)
            t.start()

    def _poll_loop(self) -> None:
        # Initial scan right after server starts
        self.trigger_scan()
        while not self._stop_event.wait(self.poll_seconds):
            self.trigger_scan()

    def trigger_scan(self) -> Dict:
        with self._lock:
            if self.is_scanning:
                return {"status": "already_scanning"}
            self.is_scanning = True
            self.last_scan_error = ""
        try:
            self.monitor.run_once()
            self.last_scan_utc = datetime.now(timezone.utc).isoformat()
            return {"status": "ok", "updated_utc": self.last_scan_utc}
        except Exception as exc:
            self.last_scan_error = str(exc)
            return {"status": "error", "error": str(exc)}
        finally:
            with self._lock:
                self.is_scanning = False

    def get_live_payload(self) -> Dict:
        m = self.monitor
        closed = m.closed_trades
        n = len(closed)
        wins = sum(1 for t in closed if float(t.get("net_pnl", 0)) > 50.0)
        losses = sum(1 for t in closed if float(t.get("net_pnl", 0)) < -50.0)
        bes = n - wins - losses
        total_net = sum(float(t.get("net_pnl", 0)) for t in closed)
        total_fee = sum(float(t.get("fee", 0)) for t in closed)
        total_slip = sum(float(t.get("slippage", 0)) for t in closed)
        gross_win = sum(float(t.get("net_pnl", 0)) for t in closed if float(t.get("net_pnl", 0)) > 0)
        gross_loss = abs(sum(float(t.get("net_pnl", 0)) for t in closed if float(t.get("net_pnl", 0)) < 0))
        pf = round(gross_win / gross_loss, 2) if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)
        wr = round(wins / n * 100.0, 2) if n > 0 else 0.0
        ret_pct = round((m.equity - m.initial_equity) / max(m.initial_equity, 1.0) * 100.0, 2)

        active_list = []
        for sym, pos in m.active_positions.items():
            mark = float(m.latest_radar.get(sym, {}).get("mark_price", pos.entry_price))
            u_r = pos.unrealized_r(mark)
            ret = (
                (mark - pos.entry_price) / pos.entry_price
                if pos.side.value == "LONG"
                else (pos.entry_price - mark) / pos.entry_price
            )
            u_pnl = pos.realized_partial_gross - pos.realized_partial_fee + pos.notional * ret - pos.entry_fee
            active_list.append(
                {
                    "signal_id": pos.signal_id,
                    "symbol": sym,
                    "side": pos.side.value,
                    "entry_price": round(pos.entry_price, 4),
                    "mark_price": round(mark, 4),
                    "notional": round(pos.notional, 2),
                    "filled_ratio": round(pos.filled_ratio * 100.0, 1),
                    "current_sl": round(pos.current_sl, 4),
                    "tp_price": round(pos.tp_price, 4),
                    "tp1_taken": pos.tp1_taken,
                    "be_protected": pos.is_breakeven_protected,
                    "trailing": pos.trailing_active,
                    "unrealized_pnl": round(u_pnl, 2),
                    "unrealized_r": round(u_r, 2),
                }
            )

        pending_list = []
        for sym, order in m.pending_orders.items():
            sig = order.signal
            pending_list.append(
                {
                    "signal_id": sig.signal_id,
                    "symbol": sym,
                    "side": sig.side.value,
                    "zone_low": sig.zone_low,
                    "zone_high": sig.zone_high,
                    "sl_price": sig.sl_price,
                    "tp_price": sig.tp_price,
                    "target_notional": order.target_notional,
                    "liq_score": sig.liq_score,
                    "exhaustion_score": sig.exhaustion_score,
                    "reasons": sig.reasons,
                }
            )

        return {
            "meta": {
                "is_scanning": self.is_scanning,
                "last_scan_utc": self.last_scan_utc,
                "last_scan_error": self.last_scan_error,
                "poll_seconds": self.poll_seconds,
                "symbols": m.symbols,
            },
            "kpi": {
                "initial_equity": round(m.initial_equity, 2),
                "equity": round(m.equity, 2),
                "return_pct": ret_pct,
                "total_net_pnl": round(total_net, 2),
                "total_fee": round(total_fee, 2),
                "total_slippage": round(total_slip, 2),
                "total_trades": n,
                "wins": wins,
                "breakevens": bes,
                "losses": losses,
                "win_rate_pct": wr,
                "profit_factor": pf,
                "active_count": len(active_list),
                "pending_count": len(pending_list),
            },
            "radar": [m.latest_radar.get(s, {"symbol": s, "status": "INIT", "zones": []}) for s in m.symbols],
            "active_positions": active_list,
            "pending_orders": pending_list,
            "closed_trades": list(reversed(closed[-50:])),
            "event_log": list(reversed(m.event_log[-40:])),
        }

    def list_reports(self) -> List[str]:
        files = sorted(self.reports_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        return [f.name for f in files]

    def get_report(self, filename: str) -> Dict:
        safe_name = Path(filename).name
        target = self.reports_dir / safe_name
        if not target.exists():
            return {"error": f"Report not found: {safe_name}"}
        return json.loads(target.read_text(encoding="utf-8"))


def make_handler(controller: DashboardController, web_dir: Path):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:
            # Suppress noisy per-request access logs
            pass

        def _send_json(self, obj: Dict, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html_path: Path) -> None:
            body = html_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self._send_html(web_dir / "index.html")
                return
            if parsed.path == "/api/live":
                self._send_json(controller.get_live_payload())
                return
            if parsed.path == "/api/reports":
                self._send_json({"files": controller.list_reports()})
                return
            if parsed.path == "/api/backtest":
                qs = parse_qs(parsed.query)
                files = controller.list_reports()
                chosen = qs.get("file", [files[0] if files else ""])[0]
                if not chosen:
                    self._send_json({"error": "No backtest reports found"}, HTTPStatus.NOT_FOUND)
                    return
                self._send_json(controller.get_report(chosen))
                return
            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/scan":
                res = controller.trigger_scan()
                self._send_json(res)
                return
            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="CH-01 Liquidity Engine Local Web Dashboard")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8765, help="Bind port")
    parser.add_argument("--config", default="config.json", help="Path to config.json")
    parser.add_argument("--poll-seconds", type=int, default=60, help="Background live scan interval")
    parser.add_argument("--no-bg-poll", action="store_true", help="Disable background live scanning")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = base_dir / cfg_path
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    controller = DashboardController(
        cfg,
        base_dir=base_dir,
        bg_poll=not args.no_bg_poll,
        poll_seconds=args.poll_seconds,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(controller, base_dir / "web"))
    print(f"[DASHBOARD] CH-01 Liquidity Engine running at http://{args.host}:{args.port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[DASHBOARD] Shutting down...")
        server.server_close()


if __name__ == "__main__":
    main()
