from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import requests

from .models import Bar

BINANCE_FAPI = "https://fapi.binance.com"

INTERVAL_MS = {
    "1m": 60_000,
    "5m": 300_000,
    "15m": 900_000,
    "1h": 3_600_000,
    "4h": 14_400_000,
}


class BinancePublicDataLoader:
    """
    Zero-cost Binance Futures public REST data loader with local disk caching.
    Fetches OHLCV (with taker buy volume), historical Open Interest, and Funding Rates.
    """

    def __init__(self, cache_dir: str | Path = "data_cache", timeout: int = 15) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": "ch01-liquidity-engine/1.0"})

    def _get(self, path: str, params: Dict) -> object:
        url = f"{BINANCE_FAPI}{path}"
        last_err: Optional[Exception] = None
        for attempt in range(4):
            try:
                resp = self.session.get(url, params=params, timeout=self.timeout)
                if resp.status_code == 429:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                resp.raise_for_status()
                return resp.json()
            except Exception as exc:
                last_err = exc
                time.sleep(0.8 * (attempt + 1))
        raise RuntimeError(f"GET {url} failed after retries: {last_err}")

    def fetch_klines(
        self,
        symbol: str,
        interval: str,
        start_ms: int,
        end_ms: int,
        use_cache: bool = True,
    ) -> List[Bar]:
        cache_path = self.cache_dir / f"klines_{symbol}_{interval}_{start_ms}_{end_ms}.json"
        if use_cache and cache_path.exists():
            raw_list = json.loads(cache_path.read_text(encoding="utf-8"))
            return [Bar(**item) for item in raw_list]

        step_ms = INTERVAL_MS[interval]
        bars: List[Bar] = []
        cursor = start_ms
        while cursor < end_ms:
            data = self._get(
                "/fapi/v1/klines",
                {
                    "symbol": symbol,
                    "interval": interval,
                    "startTime": cursor,
                    "endTime": end_ms,
                    "limit": 1500,
                },
            )
            if not data:
                break
            for row in data:
                ts = int(row[0])
                if ts > end_ms:
                    break
                bars.append(
                    Bar(
                        ts=ts,
                        open=float(row[1]),
                        high=float(row[2]),
                        low=float(row[3]),
                        close=float(row[4]),
                        volume=float(row[5]),
                        quote_volume=float(row[7]),
                        taker_buy_volume=float(row[9]),
                    )
                )
            last_ts = int(data[-1][0])
            if last_ts < cursor:
                break
            cursor = last_ts + step_ms
            if len(data) < 1500:
                break
            time.sleep(0.08)

        # Deduplicate by timestamp
        dedup: Dict[int, Bar] = {b.ts: b for b in bars}
        ordered = [dedup[k] for k in sorted(dedup.keys())]

        if use_cache and ordered:
            cache_path.write_text(
                json.dumps([b.__dict__ for b in ordered]),
                encoding="utf-8",
            )
        return ordered

    def fetch_oi_history(
        self,
        symbol: str,
        period: str,
        start_ms: int,
        end_ms: int,
        use_cache: bool = True,
    ) -> Dict[int, float]:
        """
        Fetch Binance historical Open Interest (available for ~last 30 days).
        Returns mapping {timestamp_ms: sum_open_interest_value_usdt}.
        """
        cache_path = self.cache_dir / f"oi_{symbol}_{period}_{start_ms}_{end_ms}.json"
        if use_cache and cache_path.exists():
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            return {int(k): float(v) for k, v in raw.items()}

        # Binance openInterestHist supports up to ~30 days, and each call returns up to 500 bars.
        # For 5m period Binance often caps lookback to recent ~2 days, so we also fetch 15m/1h OI
        # and paginate backward/forward cleanly to cover the full 25-28 day window.
        now_ms = int(time.time() * 1000)
        earliest_supported = now_ms - 29 * 86_400_000
        effective_start = max(start_ms, earliest_supported)
        step_ms = INTERVAL_MS[period]
        oi_map: Dict[int, float] = {}

        if effective_start >= end_ms:
            return oi_map

        # Paginate backward from end_ms so we always get the full available history without getting stuck
        cursor_end = end_ms
        while cursor_end > effective_start:
            window_start = max(effective_start, cursor_end - 500 * step_ms)
            try:
                data = self._get(
                    "/futures/data/openInterestHist",
                    {
                        "symbol": symbol,
                        "period": period,
                        "startTime": window_start,
                        "endTime": cursor_end,
                        "limit": 500,
                    },
                )
            except Exception:
                break
            if not data:
                break
            min_ts_in_batch = None
            for row in data:
                ts = int(row["timestamp"])
                oi_map[ts] = float(row["sumOpenInterestValue"])
                if min_ts_in_batch is None or ts < min_ts_in_batch:
                    min_ts_in_batch = ts
            if min_ts_in_batch is None or min_ts_in_batch >= cursor_end:
                break
            cursor_end = min_ts_in_batch - step_ms
            if len(data) < 400:
                break
            time.sleep(0.08)

        if use_cache and oi_map:
            cache_path.write_text(
                json.dumps({str(k): v for k, v in sorted(oi_map.items())}),
                encoding="utf-8",
            )
        return oi_map

    def fetch_funding_history(
        self,
        symbol: str,
        start_ms: int,
        end_ms: int,
        use_cache: bool = True,
    ) -> Dict[int, float]:
        """Fetch historical 8h funding rates -> {funding_time_ms: rate}."""
        cache_path = self.cache_dir / f"funding_{symbol}_{start_ms}_{end_ms}.json"
        if use_cache and cache_path.exists():
            raw = json.loads(cache_path.read_text(encoding="utf-8"))
            return {int(k): float(v) for k, v in raw.items()}

        funding_map: Dict[int, float] = {}
        cursor = start_ms
        while cursor < end_ms:
            data = self._get(
                "/fapi/v1/fundingRate",
                {
                    "symbol": symbol,
                    "startTime": cursor,
                    "endTime": end_ms,
                    "limit": 1000,
                },
            )
            if not data:
                break
            for row in data:
                ts = int(row["fundingTime"])
                # Align to nearest 5m boundary for matching with bars
                aligned_ts = (ts // 300_000) * 300_000
                funding_map[aligned_ts] = float(row["fundingRate"])
            last_ts = int(data[-1]["fundingTime"])
            if last_ts < cursor:
                break
            cursor = last_ts + 1
            if len(data) < 1000:
                break
            time.sleep(0.08)

        if use_cache and funding_map:
            cache_path.write_text(
                json.dumps({str(k): v for k, v in sorted(funding_map.items())}),
                encoding="utf-8",
            )
        return funding_map

    def load_aligned_dataset(
        self,
        symbol: str,
        days: int = 25,
        end_ms: Optional[int] = None,
        use_cache: bool = True,
    ) -> Tuple[List[Bar], List[Bar], List[Bar]]:
        """
        Load aligned (bars_5m, bars_1h, bars_4h) for backtesting with zero look-ahead.
        Includes extra 7-day warmup for 1h/4h bars so rolling liquidation profile is ready at t=0.
        """
        if end_ms is None:
            # Round down to the last completed 5m candle
            now_ms = int(time.time() * 1000)
            end_ms = (now_ms // 300_000) * 300_000 - 300_000
        start_5m = end_ms - days * 86_400_000
        warmup_start = start_5m - 8 * 86_400_000

        bars_5m = self.fetch_klines(symbol, "5m", start_5m, end_ms, use_cache=use_cache)
        bars_1h = self.fetch_klines(symbol, "1h", warmup_start, end_ms, use_cache=use_cache)
        bars_4h = self.fetch_klines(symbol, "4h", warmup_start, end_ms, use_cache=use_cache)

        oi_15m = self.fetch_oi_history(symbol, "15m", start_5m, end_ms, use_cache=use_cache)
        oi_1h = self.fetch_oi_history(symbol, "1h", warmup_start, end_ms, use_cache=use_cache)
        funding = self.fetch_funding_history(symbol, start_5m, end_ms, use_cache=use_cache)

        # Attach OI and funding to 5m bars (prefer 15m OI, fallback to 1h OI; strictly past/current)
        last_oi = 0.0
        for b in bars_5m:
            if b.ts in oi_15m:
                last_oi = oi_15m[b.ts]
            elif b.ts in oi_1h:
                last_oi = oi_1h[b.ts]
            b.oi = last_oi
            if b.ts in funding:
                b.funding_rate = funding[b.ts]

        last_oi_1h = 0.0
        for b in bars_1h:
            if b.ts in oi_1h:
                last_oi_1h = oi_1h[b.ts]
            b.oi = last_oi_1h

        return bars_5m, bars_1h, bars_4h

    def fetch_live_snapshot(
        self,
        symbol: str,
        lookback_days: int = 7,
    ) -> Tuple[List[Bar], List[Bar], List[Bar], float]:
        """Fetch fresh live window for real-time paper monitoring."""
        now_ms = int(time.time() * 1000)
        end_ms = now_ms
        start_5m = now_ms - 18 * 3_600_000          # last 18h of 5m bars
        start_htf = now_ms - (lookback_days + 1) * 86_400_000

        bars_5m = self.fetch_klines(symbol, "5m", start_5m, end_ms, use_cache=False)
        bars_1h = self.fetch_klines(symbol, "1h", start_htf, end_ms, use_cache=False)
        bars_4h = self.fetch_klines(symbol, "4h", start_htf, end_ms, use_cache=False)
        oi_5m = self.fetch_oi_history(symbol, "5m", start_5m, end_ms, use_cache=False)
        oi_1h = self.fetch_oi_history(symbol, "1h", start_htf, end_ms, use_cache=False)

        last_oi = 0.0
        for b in bars_5m:
            if b.ts in oi_5m:
                last_oi = oi_5m[b.ts]
            b.oi = last_oi

        last_oi_1h = 0.0
        for b in bars_1h:
            if b.ts in oi_1h:
                last_oi_1h = oi_1h[b.ts]
            b.oi = last_oi_1h

        prem = self._get("/fapi/v1/premiumIndex", {"symbol": symbol})
        mark_price = float(prem["markPrice"])
        return bars_5m, bars_1h, bars_4h, mark_price
