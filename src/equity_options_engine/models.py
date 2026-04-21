from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Dict, List, Literal, Sequence


OptionType = Literal["call", "put"]


@dataclass(slots=True)
class OptionContract:
    symbol: str
    underlying: str
    option_type: OptionType
    strike: float
    expiry: date
    bid: float
    ask: float
    last: float
    volume: int = 0
    open_interest: int = 0
    implied_vol: float | None = None

    @property
    def mid(self) -> float:
        if self.bid > 0 and self.ask > 0:
            return (self.bid + self.ask) / 2.0
        return self.last


@dataclass(slots=True)
class UnderlyingSnapshot:
    symbol: str
    spot: float
    as_of: date
    risk_free_rate: float = 0.03
    dividend_yield: float = 0.0


@dataclass(slots=True)
class MarketSnapshot:
    underlying: UnderlyingSnapshot
    contracts: List[OptionContract]


@dataclass(slots=True)
class Greeks:
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


@dataclass(slots=True)
class SurfacePoint:
    strike: float
    maturity: float
    implied_vol: float


@dataclass(slots=True)
class SurfaceGrid:
    strikes: List[float]
    maturities: List[float]
    values: List[List[float]]

    def to_dict(self) -> Dict[str, List[float] | List[List[float]]]:
        return {
            "strikes": self.strikes,
            "maturities": self.maturities,
            "values": self.values,
        }


@dataclass(slots=True)
class HestonParameters:
    kappa: float
    theta: float
    sigma: float
    rho: float
    v0: float

    def as_dict(self) -> Dict[str, float]:
        return {
            "kappa": self.kappa,
            "theta": self.theta,
            "sigma": self.sigma,
            "rho": self.rho,
            "v0": self.v0,
        }


@dataclass(slots=True)
class MispricingSignal:
    contract: OptionContract
    market_price: float
    model_price: float
    relative_error: float
    direction: Literal["buy", "sell"]


@dataclass(slots=True)
class Position:
    contract: OptionContract
    quantity: int
    entry_price: float


@dataclass(slots=True)
class PortfolioRisk:
    net_delta: float
    net_gamma: float
    net_vega: float
    net_theta: float
    net_rho: float


@dataclass(slots=True)
class BacktestTrade:
    contract_symbol: str
    direction: Literal["buy", "sell"]
    entry_price: float
    exit_price: float
    pnl: float


@dataclass(slots=True)
class BacktestResult:
    trades: List[BacktestTrade] = field(default_factory=list)
    total_pnl: float = 0.0
    average_pnl: float = 0.0
    win_rate: float = 0.0
    sharpe_ratio: float = 0.0


@dataclass(slots=True)
class WorkflowResult:
    snapshot: MarketSnapshot
    surface: SurfaceGrid
    calibrated_heston: HestonParameters
    signals: List[MispricingSignal]
    portfolio_risk: PortfolioRisk
    backtest: BacktestResult


@dataclass(slots=True)
class PricingAccuracyMetrics:
    contract_count: int
    mae: float
    rmse: float
    mape: float
    within_5pct: float
    within_10pct: float


@dataclass(slots=True)
class HistoricalStudySlice:
    symbol: str
    as_of: date
    contract_count: int
    black_scholes: PricingAccuracyMetrics
    binomial: PricingAccuracyMetrics
    heston: PricingAccuracyMetrics


@dataclass(slots=True)
class HistoricalStudyResult:
    source: str
    symbols: List[str]
    dates: List[date]
    total_contracts: int
    slices: List[HistoricalStudySlice]
    aggregate_black_scholes: PricingAccuracyMetrics
    aggregate_binomial: PricingAccuracyMetrics
    aggregate_heston: PricingAccuracyMetrics


def unique_sorted(values: Sequence[float]) -> List[float]:
    return sorted({round(value, 10) for value in values})
