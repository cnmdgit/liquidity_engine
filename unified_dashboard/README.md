# 三引擎综合监控看板（Unified Dashboard Hub）

把三套独立策略引擎的实时纸盘看板聚合到同一个网页入口（默认 `http://127.0.0.1:8760`），**零第三方依赖**（纯 Python 3 标准库），不重复拉取交易所 API：

- **CH-01 流动性反转**（`liquidity_engine` → `http://127.0.0.1:8765`）
- **US-GEX-01 美股期权墙**（`us_gex_engine` → `http://127.0.0.1:8766`）
- **Astra V2 趋势双轨**（`astra_trend_engine` → `http://127.0.0.1:8767`）

## 功能
1. **总览大盘**：合并 3 套引擎的在线状态、总净值（MTM）、已实现/浮动盈亏、跨策略在途持仓、跨策略挂单和跨策略平仓明细，支持一键「全部立即扫描」。
2. **内嵌子看板反向代理**：顶部标签可直接切入各引擎原版完整看板（通过 `/embed/<engine>/` 自动代理），**VPS 上只需转发 `8760` 这一个端口**就能看全套四个界面。

## 本地启动
先确保 3 套引擎看板按需启动，再运行：
```powershell
cd d:\taoli\unified_dashboard
python hub_server.py --host 127.0.0.1 --port 8760
```
浏览器打开 `http://127.0.0.1:8760`。

## VPS 部署（Debian 12 systemd）
```bash
cat <<'EOF' > /etc/systemd/system/unified-dashboard.service
[Unit]
Description=Unified Multi-Strategy Trading Dashboard Hub (port 8760)
After=network-online.target

[Service]
Type=simple
WorkingDirectory=/opt/unified_dashboard
ExecStart=/usr/bin/python3 /opt/unified_dashboard/hub_server.py --host 127.0.0.1 --port 8760
Restart=always
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload && systemctl enable --now unified-dashboard
```
本地只需一条 SSH 隧道（单端口 `8760`）：
```powershell
ssh -p 45103 -L 8760:127.0.0.1:8760 root@85.189.71.15 -N
```
