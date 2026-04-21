from __future__ import annotations

from equity_options_engine.models import PortfolioRisk, Position
from equity_options_engine.pricing import black_scholes
from equity_options_engine.time_utils import time_to_maturity


def aggregate_risk(positions: list[Position], spot: float, valuation_date, rate: float, dividend: float) -> PortfolioRisk:
    totals = {"delta": 0.0, "gamma": 0.0, "vega": 0.0, "theta": 0.0, "rho": 0.0}
    for position in positions:
        maturity = time_to_maturity(valuation_date, position.contract.expiry)
        vol = position.contract.implied_vol or 0.2
        greeks = black_scholes.greeks(
            spot,
            position.contract.strike,
            maturity,
            rate,
            dividend,
            vol,
            position.contract.option_type,
        )
        totals["delta"] += greeks.delta * position.quantity
        totals["gamma"] += greeks.gamma * position.quantity
        totals["vega"] += greeks.vega * position.quantity
        totals["theta"] += greeks.theta * position.quantity
        totals["rho"] += greeks.rho * position.quantity
    return PortfolioRisk(
        net_delta=totals["delta"],
        net_gamma=totals["gamma"],
        net_vega=totals["vega"],
        net_theta=totals["theta"],
        net_rho=totals["rho"],
    )
