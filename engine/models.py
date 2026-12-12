from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional


class Side(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"


class OrderState(str, Enum):
    PENDING = "PENDING"         # Waiting outside entry zone with mid limit
    PARTIAL_40 = "PARTIAL_40"   # 40% market filled, 60% limit resting
    FULL_100 = "FULL_100"       # 100% filled
    EXPIRED = "EXPIRED"         # Expired or invalidated before fill
    CLOSED = "CLOSED"


class ExitReason(str, Enum):
    STOP_LOSS = "STOP_LOSS"
    BE_EXIT = "BE_EXIT"
    TP1_THEN_BE = "TP1_THEN_BE"
    EARLY_SWING_LOCK = "EARLY_SWING_LOCK"
    TRAILING_TP = "TRAILING_TP"
    FULL_TP = "FULL_TP"
    TIME_EXIT = "TIME_EXIT"


@dataclass
class Bar:
    ts: int                     # Open timestamp in ms
    open: float
    high: float
    low: float
    close: float
    volume: float               # Base asset volume
    quote_volume: float         # Quote asset (USDT) volume
    taker_buy_volume: float     # Taker buy base volume
    oi: float = 0.0             # Open interest (base or USD aligned consistently)
    funding_rate: float = 0.0   # Applied when bar aligns with 8h funding settlement

    @property
    def taker_buy_ratio(self) -> float:
        if self.volume <= 0:
            return 0.5
        return self.taker_buy_volume / self.volume

    @property
    def cvd_delta(self) -> float:
        # Taker buy - taker sell (in base volume)
        return 2.0 * self.taker_buy_volume - self.volume

    @property
    def range_size(self) -> float:
        return max(self.high - self.low, 1e-12)

    @property
    def body_size(self) -> float:
        return abs(self.close - self.open)

    @property
    def upper_wick_ratio(self) -> float:
        return (self.high - max(self.open, self.close)) / self.range_size

    @property
    def lower_wick_ratio(self) -> float:
        return (min(self.open, self.close) - self.low) / self.range_size


@dataclass
class LiqZone:
    symbol: str
    side: str                   # "SHORT_LIQ" (above price) or "LONG_LIQ" (below price)
    price_low: float
    price_high: float
    center_price: float
    liq_score: float            # Relative intensity: <40 low, 40-80 mid, 80-150 high, >150 extreme
    has_structure_confluence: bool = False

    @property
    def bucket(self) -> str:
        if self.liq_score >= 150.0:
            return "EXTREME"
        if self.liq_score >= 80.0:
            return "HIGH"
        if self.liq_score >= 40.0:
            return "MEDIUM"
        return "LOW"


@dataclass
class LiquiditySignal:
    signal_id: str
    symbol: str
    side: Side
    created_ts: int             # ms
    expire_ts: int              # ms
    zone_low: float
    zone_high: float
    sl_price: float
    tp_price: float
    exhaustion_score: float
    liq_score: float
    sweep_extreme: float
    reasons: List[str] = field(default_factory=list)

    @property
    def zone_mid(self) -> float:
        return (self.zone_low + self.zone_high) / 2.0


@dataclass
class PendingOrder:
    signal: LiquiditySignal
    target_notional: float
    state: OrderState = OrderState.PENDING
    filled_notional: float = 0.0
    avg_entry_price: float = 0.0
    total_fee: float = 0.0
    total_slippage: float = 0.0
    resting_limit_price: Optional[float] = None
    resting_limit_notional: float = 0.0
    first_fill_ts: Optional[int] = None

    @property
    def filled_ratio(self) -> float:
        if self.target_notional <= 0:
            return 0.0
        return min(1.0, self.filled_notional / self.target_notional)

    def add_fill(self, price: float, notional: float, fee: float, slippage: float, ts: int) -> None:
        if notional <= 0:
            return
        new_total = self.filled_notional + notional
        self.avg_entry_price = (
            (self.avg_entry_price * self.filled_notional + price * notional) / new_total
        )
        self.filled_notional = new_total
        self.total_fee += fee
        self.total_slippage += slippage
        if self.first_fill_ts is None:
            self.first_fill_ts = ts


@dataclass
class Position:
    signal_id: str
    symbol: str
    side: Side
    open_ts: int
    entry_price: float
    notional: float
    initial_sl: float
    current_sl: float
    tp_price: float
    entry_fee: float = 0.0
    entry_slippage: float = 0.0
    funding_paid: float = 0.0
    is_breakeven_protected: bool = False
    trailing_active: bool = False
    peak_price: float = 0.0
    peak_r: float = 0.0
    filled_ratio: float = 1.0
    addon_count: int = 0        # Always 0 under no-addon invariant
    resting_limit_price: Optional[float] = None
    resting_limit_notional: float = 0.0
    expire_ts: int = 0
    zone_low: float = 0.0
    zone_high: float = 0.0
    target_notional: float = 0.0
    exhaustion_score: float = 0.0
    liq_score: float = 0.0
    # V3 partial TP1 tracking
    tp1_taken: bool = False
    realized_partial_gross: float = 0.0
    realized_partial_fee: float = 0.0
    realized_partial_slippage: float = 0.0
    peak_notional: float = 0.0
    # Timestamp of a bar-close market fill (2nd layer chase / expiry). Exits must not be
    # evaluated against that same bar's high/low, since those extremes occurred BEFORE the fill.
    last_market_fill_ts: int = 0

    def __post_init__(self) -> None:
        if self.peak_price <= 0:
            self.peak_price = self.entry_price
        if self.target_notional <= 0:
            self.target_notional = self.notional
        if self.peak_notional <= 0:
            self.peak_notional = self.notional

    @property
    def r_distance(self) -> float:
        return max(abs(self.entry_price - self.initial_sl), 1e-12)

    def unrealized_r(self, price: float) -> float:
        diff = (price - self.entry_price) if self.side == Side.LONG else (self.entry_price - price)
        return diff / self.r_distance


@dataclass
class TradeRecord:
    signal_id: str
    symbol: str
    side: Side
    open_ts: int
    close_ts: int
    entry_price: float
    exit_price: float
    notional: float
    filled_ratio: float
    exit_reason: ExitReason
    gross_pnl: float
    fee_cost: float
    slippage_cost: float
    funding_cost: float
    net_pnl: float
    r_multiple: float
    peak_r: float
    hold_hours: float
    exhaustion_score: float
    liq_score: float
    meta: Dict[str, float] = field(default_factory=dict)
