# CH-01 策略-流动性（LIQUIDITY ENGINE）

基于免费公开 API（Binance Futures 公开行情/OI/资金费率）实现的 **CH-01 流动性引擎**，包含：
- **零未来函数历史回测引擎**（滚动 7 日清算剖面重建 + 4H BSL/SSL 共振 + 真实 Taker/Maker 费率、滑点与资金费率）
- **40/60 双层区间建仓状态机 + 禁补仓铁律 + BTC/ETH 相关性风控**
- **4 级动态离场引擎**（硬止损 / 保本保护 / 提前锁波段 / ATR 追踪止盈 / 固定 TP）
- **实时信号监控 + 纸盘模拟（Paper Trading）+ Discord/Webhook 推送**

## 快速运行

### 1. 运行单元测试
```powershell
cd d:\taoli\liquidity_engine
python -m unittest discover -s tests -v
```

### 2. 运行历史回测（默认最近 25 天，含真实 5m/1h OI 与资金费率）
```powershell
cd d:\taoli\liquidity_engine
python run_backtest.py --days 25 --save-json reports/backtest_25d.json
```

### 3. 运行实时信号监控 + 纸盘模拟
```powershell
cd d:\taoli\liquidity_engine
# 单次巡检测试
python run_paper.py --once

# 持续运行（在 config.json 的 paper_monitor.webhook_url 填入 Discord Webhook 即可推送告警）
python run_paper.py
```
