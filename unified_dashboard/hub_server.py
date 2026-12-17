from __future__ import annotations

import argparse
import json
import re
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse


def _http_json(url: str, method: str = "GET", timeout: float = 4.0) -> Tuple[Optional[Dict], str]:
    req = urllib.request.Request(url, method=method, headers={"Accept": "application/json"})
    if method == "POST":
        req.data = b"{}"
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw), ""
    except urllib.error.URLError as exc:
        return None, str(exc.reason or exc)
    except Exception as exc:
        return None, str(exc)


def _to_ts_ms(val: Any) -> int:
    if isinstance(val, (int, float)):
        return int(val * 1000) if val < 10_000_000_000 else int(val)
    if isinstance(val, str) and val.strip():
        try:
            s = val.strip().replace("Z", "+00:00")
            return int(datetime.fromisoformat(s).timestamp() * 1000)
        except Exception:
            return 0
    return 0


def normalize_ch01(raw: Dict, meta_cfg: Dict) -> Dict:
    kpi = raw.get("kpi", {})
    meta = raw.get("meta", {})
    init_eq = float(kpi.get("initial_equity", 100000.0))
    eq = float(kpi.get("equity", init_eq))
    active = raw.get("active_positions", [])
    unreal = sum(float(p.get("unrealized_pnl", 0.0)) for p in active)
    mtm_eq = round(eq + unreal, 2)
    ret_pct = round((mtm_eq - init_eq) / max(init_eq, 1.0) * 100.0, 2)

    positions = [
        {
            "engine_id": "ch01",
            "engine_name": meta_cfg["name"],
            "symbol": p.get("symbol", ""),
            "side": p.get("side", ""),
            "entry_price": p.get("entry_price"),
            "mark_price": p.get("mark_price"),
            "notional": float(p.get("notional", 0.0)),
            "sl_price": p.get("current_sl"),
            "tp_price": p.get("tp_price"),
            "unrealized_pnl": float(p.get("unrealized_pnl", 0.0)),
            "unrealized_r": float(p.get("unrealized_r", 0.0)),
            "note": f"成交{p.get('filled_ratio', 100)}%" + (" · TP1已锁" if p.get("tp1_taken") else ""),
        }
        for p in active
    ]
    pending = [
        {
            "engine_id": "ch01",
            "engine_name": meta_cfg["name"],
            "symbol": o.get("symbol", ""),
            "side": o.get("side", ""),
            "zone": f"[{o.get('zone_low')} ~ {o.get('zone_high')}]",
            "target_notional": float(o.get("target_notional", 0.0)),
            "sl_price": o.get("sl_price"),
            "tp_price": o.get("tp_price"),
            "note": f"清算分 {o.get('liq_score')} · 衰竭 {o.get('exhaustion_score')}",
        }
        for o in raw.get("pending_orders", [])
    ]
    trades = [
        {
            "engine_id": "ch01",
            "engine_name": meta_cfg["name"],
            "close_ts": _to_ts_ms(t.get("close_ts") or t.get("closed_utc") or t.get("close_time")),
            "symbol": t.get("symbol", ""),
            "side": t.get("side", ""),
            "entry_price": t.get("entry_price") if t.get("entry_price") is not None else t.get("entry"),
            "exit_price": t.get("exit_price") if t.get("exit_price") is not None else t.get("exit"),
            "notional": float(t.get("notional", 0.0)),
            "exit_reason": t.get("exit_reason") or t.get("reason") or "",
            "net_pnl": float(t.get("net_pnl", 0.0)),
            "r_multiple": float(t["r_multiple"]) if t.get("r_multiple") is not None else None,
        }
        for t in raw.get("closed_trades", [])
    ]

    return {
        "engine_id": "ch01",
        "name": meta_cfg["name"],
        "badge": meta_cfg["badge"],
        "online": True,
        "error": "",
        "last_scan_utc": meta.get("last_scan_utc", ""),
        "initial_equity": round(init_eq, 2),
        "realized_equity": round(eq, 2),
        "unrealized_pnl": round(unreal, 2),
        "mtm_equity": mtm_eq,
        "net_pnl": round(float(kpi.get("total_net_pnl", eq - init_eq)), 2),
        "return_pct": ret_pct,
        "total_trades": int(kpi.get("total_trades", 0)),
        "wins": int(kpi.get("wins", 0)),
        "losses": int(kpi.get("losses", 0)),
        "win_rate_pct": float(kpi.get("win_rate_pct", 0.0)),
        "profit_factor": float(kpi.get("profit_factor", 0.0)),
        "active_count": len(positions),
        "pending_count": len(pending),
        "sub_status": f"标的 {len(meta.get('symbols', []))} 个",
        "positions": positions,
        "pending": pending,
        "trades": trades,
    }


def normalize_us_gex(raw: Dict, meta_cfg: Dict) -> Dict:
    st = raw.get("stats", {})
    sess = raw.get("session", {})
    init_eq = float(raw.get("initial_equity", 100000.0))
    eq = float(raw.get("equity", init_eq))
    active = raw.get("active_positions", [])
    unreal = sum(float(p.get("unrealized_pnl", 0.0)) for p in active)
    mtm_eq = round(eq + unreal, 2)
    ret_pct = round((mtm_eq - init_eq) / max(init_eq, 1.0) * 100.0, 2)

    positions = [
        {
            "engine_id": "us_gex",
            "engine_name": meta_cfg["name"],
            "symbol": p.get("symbol", ""),
            "side": p.get("side", ""),
            "entry_price": p.get("entry_price"),
            "mark_price": p.get("mark_price"),
            "notional": float(p.get("notional", 0.0)),
            "sl_price": p.get("current_sl"),
            "tp_price": p.get("tp_price"),
            "unrealized_pnl": float(p.get("unrealized_pnl", 0.0)),
            "unrealized_r": 0.0,
            "note": f"Wall {p.get('wall_strike')} · {p.get('gex_regime')}",
        }
        for p in active
    ]
    pending = []
    for o in raw.get("pending_orders", []):
        sig = o.get("signal", {})
        pending.append(
            {
                "engine_id": "us_gex",
                "engine_name": meta_cfg["name"],
                "symbol": sig.get("symbol", ""),
                "side": sig.get("side", ""),
                "zone": f"[{sig.get('zone_low')} ~ {sig.get('zone_high')}]",
                "target_notional": float(o.get("target_notional", 0.0)),
                "sl_price": sig.get("sl_price"),
                "tp_price": sig.get("tp_price"),
                "note": f"Wall {sig.get('wall_strike')} · {sig.get('exhaustion_score')}分",
            }
        )
    trades = [
        {
            "engine_id": "us_gex",
            "engine_name": meta_cfg["name"],
            "close_ts": _to_ts_ms(t.get("close_ts")),
            "symbol": t.get("symbol", ""),
            "side": t.get("side", ""),
            "entry_price": t.get("entry_price"),
            "exit_price": t.get("exit_price"),
            "notional": float(t.get("notional", 0.0)),
            "exit_reason": t.get("exit_reason", ""),
            "net_pnl": float(t.get("net_pnl", 0.0)),
            "r_multiple": float(t.get("r_multiple", 0.0)),
        }
        for t in raw.get("closed_trades", [])
    ]

    phase = sess.get("phase", "-")
    half_note = " (半日市)" if sess.get("is_half_day") else ""
    return {
        "engine_id": "us_gex",
        "name": meta_cfg["name"],
        "badge": meta_cfg["badge"],
        "online": True,
        "error": "",
        "last_scan_utc": raw.get("last_scan_utc", ""),
        "initial_equity": round(init_eq, 2),
        "realized_equity": round(eq, 2),
        "unrealized_pnl": round(unreal, 2),
        "mtm_equity": mtm_eq,
        "net_pnl": round(float(st.get("net_pnl", eq - init_eq)), 2),
        "return_pct": ret_pct,
        "total_trades": int(st.get("total_trades", 0)),
        "wins": int(st.get("wins", 0)),
        "losses": int(st.get("losses", 0)),
        "win_rate_pct": float(st.get("win_rate_pct", 0.0)),
        "profit_factor": float(st.get("profit_factor", 0.0)),
        "active_count": len(positions),
        "pending_count": len(pending),
        "sub_status": f"{phase}{half_note}",
        "positions": positions,
        "pending": pending,
        "trades": trades,
    }


def normalize_astra(raw: Dict, meta_cfg: Dict) -> Dict:
    profiles = raw.get("profiles", [])
    init_eq = sum(float(p.get("initial_equity", 100000.0)) for p in profiles) or 100000.0
    realized_eq = sum(float(p.get("realized_equity", 0.0)) for p in profiles)
    unreal = sum(float(p.get("unrealized_pnl", 0.0)) for p in profiles)
    mtm_eq = round(realized_eq + unreal, 2)
    ret_pct = round((mtm_eq - init_eq) / max(init_eq, 1.0) * 100.0, 2)

    positions: List[Dict] = []
    trades: List[Dict] = []
    all_closed_pnl: List[float] = []
    sub_parts: List[str] = []

    for prof in profiles:
        plabel = prof.get("label") or prof.get("profile_id", "Astra")
        sub_parts.append(f"{prof.get('main_tf','2h')}/{prof.get('htf_tf','4h')}: {prof.get('return_pct',0):+.2f}%")
        for p in prof.get("active_positions", []):
            notional = float(p.get("remaining_qty", 0.0)) * float(p.get("mark_price", p.get("entry_price", 0.0)))
            positions.append(
                {
                    "engine_id": "astra",
                    "engine_name": f"{meta_cfg['name']} ({prof.get('main_tf','')}/{prof.get('htf_tf','')})",
                    "symbol": p.get("symbol", ""),
                    "side": p.get("side", ""),
                    "entry_price": p.get("entry_price"),
                    "mark_price": p.get("mark_price"),
                    "notional": round(notional, 2),
                    "sl_price": p.get("current_sl") or p.get("stop_price"),
                    "tp_price": p.get("t2_price") or p.get("tp_price"),
                    "unrealized_pnl": float(p.get("unrealized_pnl", 0.0)),
                    "unrealized_r": float(p.get("unrealized_r", 0.0)),
                    "note": plabel,
                }
            )
        for t in prof.get("closed_trades", []):
            pnl = float(t.get("net_pnl", 0.0))
            all_closed_pnl.append(pnl)
            trades.append(
                {
                    "engine_id": "astra",
                    "engine_name": f"{meta_cfg['name']} ({prof.get('main_tf','')}/{prof.get('htf_tf','')})",
                    "close_ts": _to_ts_ms(t.get("close_ts") or t.get("closed_utc") or t.get("exit_ts")),
                    "symbol": t.get("symbol", ""),
                    "side": t.get("side", ""),
                    "entry_price": t.get("entry_price"),
                    "exit_price": t.get("exit_price"),
                    "notional": float(t.get("notional", 0.0)),
                    "exit_reason": t.get("exit_reason", ""),
                    "net_pnl": pnl,
                    "r_multiple": float(t.get("r_multiple", 0.0)),
                }
            )

    wins = sum(1 for x in all_closed_pnl if x > 0)
    losses = sum(1 for x in all_closed_pnl if x < 0)
    gw = sum(x for x in all_closed_pnl if x > 0)
    gl = abs(sum(x for x in all_closed_pnl if x < 0))
    pf = round(gw / gl, 2) if gl > 1e-9 else (99.0 if gw > 0 else 0.0)
    wr = round(wins / len(all_closed_pnl) * 100.0, 1) if all_closed_pnl else 0.0

    return {
        "engine_id": "astra",
        "name": meta_cfg["name"],
        "badge": meta_cfg["badge"],
        "online": True,
        "error": "",
        "last_scan_utc": raw.get("last_scan_utc", ""),
        "initial_equity": round(init_eq, 2),
        "realized_equity": round(realized_eq, 2),
        "unrealized_pnl": round(unreal, 2),
        "mtm_equity": mtm_eq,
        "net_pnl": round(realized_eq - init_eq, 2),
        "return_pct": ret_pct,
        "total_trades": len(all_closed_pnl),
        "wins": wins,
        "losses": losses,
        "win_rate_pct": wr,
        "profit_factor": pf,
        "active_count": len(positions),
        "pending_count": 0,
        "sub_status": " | ".join(sub_parts) if sub_parts else f"{len(profiles)} 轨道",
        "positions": positions,
        "pending": [],
        "trades": trades,
    }


NORMALIZERS = {
    "ch01": normalize_ch01,
    "us_gex": normalize_us_gex,
    "astra": normalize_astra,
}


def inject_embed_fetch_rewriter(html: str, engine_id: str) -> str:
    """
    Rewrite root-relative fetch('/api/...') calls inside embedded child dashboards
    to '/embed/<engine_id>/api/...' so all 3 child dashboards work through the single Hub port!
    """
    snippet = (
        f"<script>(function(){{"
        f"const _f=window.fetch.bind(window);"
        f"window.fetch=function(u,o){{"
        f"if(typeof u==='string'&&u.startsWith('/api/'))u='/embed/{engine_id}'+u;"
        f"return _f(u,o);"
        f"}};"
        f"}})();</script>"
    )
    if re.search(r"<head[^>]*>", html, flags=re.IGNORECASE):
        return re.sub(r"(<head[^>]*>)", r"\1" + snippet, html, count=1, flags=re.IGNORECASE)
    return snippet + html


class UnifiedHubController:
    def __init__(self, cfg: Dict) -> None:
        self.cfg = cfg
        self.engines: Dict[str, Dict] = cfg["engines"]
        self.timeout: float = float(cfg.get("timeout_seconds", 4.0))

    def _fetch_one(self, eid: str, ecfg: Dict) -> Dict:
        url = ecfg["base_url"].rstrip("/") + ecfg["state_path"]
        raw, err = _http_json(url, method="GET", timeout=self.timeout)
        if raw is None:
            return {
                "engine_id": eid,
                "name": ecfg["name"],
                "badge": ecfg["badge"],
                "online": False,
                "error": err,
                "last_scan_utc": "",
                "initial_equity": 0.0,
                "realized_equity": 0.0,
                "unrealized_pnl": 0.0,
                "mtm_equity": 0.0,
                "net_pnl": 0.0,
                "return_pct": 0.0,
                "total_trades": 0,
                "wins": 0,
                "losses": 0,
                "win_rate_pct": 0.0,
                "profit_factor": 0.0,
                "active_count": 0,
                "pending_count": 0,
                "sub_status": f"离线 ({ecfg['base_url']})",
                "positions": [],
                "pending": [],
                "trades": [],
            }
        norm_fn = NORMALIZERS[eid]
        return norm_fn(raw, ecfg)

    def get_overview(self) -> Dict:
        ordered_ids = list(self.engines.keys())
        with ThreadPoolExecutor(max_workers=max(len(ordered_ids), 1)) as ex:
            results = list(ex.map(lambda eid: self._fetch_one(eid, self.engines[eid]), ordered_ids))

        online_list = [r for r in results if r["online"]]
        total_init = sum(r["initial_equity"] for r in online_list)
        total_mtm = sum(r["mtm_equity"] for r in online_list)
        total_unreal = sum(r["unrealized_pnl"] for r in online_list)
        total_realized_pnl = sum(r["net_pnl"] for r in online_list)
        total_ret_pct = round((total_mtm - total_init) / max(total_init, 1.0) * 100.0, 2) if total_init > 0 else 0.0

        all_positions: List[Dict] = []
        all_pending: List[Dict] = []
        all_trades: List[Dict] = []
        for r in results:
            all_positions.extend(r["positions"])
            all_pending.extend(r["pending"])
            all_trades.extend(r["trades"])
        all_trades.sort(key=lambda t: t.get("close_ts", 0), reverse=True)

        total_trades = sum(r["total_trades"] for r in online_list)
        total_wins = sum(r["wins"] for r in online_list)
        total_losses = sum(r["losses"] for r in online_list)

        return {
            "server_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "summary": {
                "online_count": len(online_list),
                "total_engines": len(results),
                "initial_equity": round(total_init, 2),
                "mtm_equity": round(total_mtm, 2),
                "realized_pnl": round(total_realized_pnl, 2),
                "unrealized_pnl": round(total_unreal, 2),
                "return_pct": total_ret_pct,
                "active_positions": len(all_positions),
                "pending_orders": len(all_pending),
                "total_trades": total_trades,
                "wins": total_wins,
                "losses": total_losses,
                "win_rate_pct": round(total_wins / total_trades * 100.0, 1) if total_trades else 0.0,
            },
            "engines": [
                {k: v for k, v in r.items() if k not in ("positions", "pending", "trades")}
                for r in results
            ],
            "active_positions": all_positions,
            "pending_orders": all_pending,
            "closed_trades": all_trades[:80],
        }

    def trigger_scan(self, target_id: Optional[str] = None) -> Dict:
        ids = [target_id] if (target_id and target_id in self.engines) else list(self.engines.keys())
        out: Dict[str, Any] = {}
        with ThreadPoolExecutor(max_workers=max(len(ids), 1)) as ex:
            futs = {
                eid: ex.submit(
                    _http_json,
                    self.engines[eid]["base_url"].rstrip("/") + self.engines[eid]["scan_path"],
                    "POST",
                    12.0,
                )
                for eid in ids
            }
            for eid, f in futs.items():
                res, err = f.result()
                out[eid] = res if res is not None else {"status": "offline", "error": err}
        return {"status": "ok", "results": out}

    def proxy_embed(self, engine_id: str, sub_path: str, method: str = "GET", body: bytes = b"") -> Tuple[int, str, bytes]:
        if engine_id not in self.engines:
            return 404, "text/plain; charset=utf-8", b"Unknown engine"
        ecfg = self.engines[engine_id]
        target = ecfg["base_url"].rstrip("/") + (sub_path if sub_path.startswith("/") else "/" + sub_path)
        req = urllib.request.Request(target, method=method)
        if method == "POST":
            req.data = body or b"{}"
            req.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(req, timeout=max(self.timeout, 10.0)) as resp:
                ctype = resp.headers.get("Content-Type", "application/octet-stream")
                data = resp.read()
                if "text/html" in ctype.lower():
                    html = inject_embed_fetch_rewriter(data.decode("utf-8", errors="replace"), engine_id)
                    data = html.encode("utf-8")
                return resp.status, ctype, data
        except Exception as exc:
            offline_html = (
                f"<html><body style='background:#0b0f17;color:#e5ecf6;font-family:sans-serif;padding:40px;'>"
                f"<h3>{ecfg['name']} 当前离线</h3>"
                f"<p style='color:#94a3b8'>无法连接到 <code>{ecfg['base_url']}</code>：{exc}</p>"
                f"<p style='color:#94a3b8'>请确认对应引擎看板已启动。</p></body></html>"
            )
            return 503, "text/html; charset=utf-8", offline_html.encode("utf-8")


def make_handler(hub: UnifiedHubController, web_dir: Path):
    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, ctype: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, data: Dict, status: int = 200) -> None:
            self._send(status, "application/json; charset=utf-8", json.dumps(data, ensure_ascii=False).encode("utf-8"))

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ("/", "/index.html"):
                self._send(HTTPStatus.OK, "text/html; charset=utf-8", (web_dir / "index.html").read_bytes())
                return
            if path == "/api/overview":
                self._send_json(hub.get_overview())
                return
            if path == "/api/health":
                self._send_json({"status": "ok", "service": "unified_dashboard"})
                return
            if path.startswith("/embed/"):
                rest = path[len("/embed/"):]
                parts = rest.split("/", 1)
                eid = parts[0]
                sub = "/" + parts[1] if len(parts) > 1 and parts[1] else "/"
                if parsed.query:
                    sub = f"{sub}?{parsed.query}"
                st, ct, body = hub.proxy_embed(eid, sub, method="GET")
                self._send(st, ct, body)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = self.rfile.read(length) if length > 0 else b""
            if path == "/api/scan":
                self._send_json(hub.trigger_scan())
                return
            if path.startswith("/api/scan/"):
                eid = path[len("/api/scan/"):].strip("/")
                self._send_json(hub.trigger_scan(eid))
                return
            if path.startswith("/embed/"):
                rest = path[len("/embed/"):]
                parts = rest.split("/", 1)
                eid = parts[0]
                sub = "/" + parts[1] if len(parts) > 1 and parts[1] else "/"
                st, ct, resp_body = hub.proxy_embed(eid, sub, method="POST", body=body)
                self._send(st, ct, resp_body)
                return
            self.send_error(HTTPStatus.NOT_FOUND)

        def log_message(self, fmt: str, *args) -> None:
            return

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(description="Unified Multi-Strategy Trading Dashboard Hub (CH-01 + US-GEX + Astra)")
    parser.add_argument("--config", default="config.json")
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = base_dir / cfg_path
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))

    host = args.host or str(cfg.get("host", "127.0.0.1"))
    port = args.port or int(cfg.get("port", 8760))
    hub = UnifiedHubController(cfg)
    server = ThreadingHTTPServer((host, port), make_handler(hub, base_dir / "web"))
    print(f"[UNIFIED HUB] Running at http://{host}:{port} -> CH-01(:8765) + US-GEX(:8766) + Astra(:8767)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
