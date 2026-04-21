from __future__ import annotations

import math

from equity_options_engine.models import HestonParameters, OptionType
from equity_options_engine.pricing import black_scholes


def effective_volatility(
    spot: float,
    strike: float,
    maturity: float,
    params: HestonParameters,
) -> float:
    if maturity <= 0:
        return math.sqrt(max(params.v0, 1e-6))

    log_moneyness = math.log(max(spot, 1e-8) / max(strike, 1e-8))
    long_run_var = params.theta + (params.v0 - params.theta) * math.exp(-params.kappa * maturity)
    skew_adjustment = 1.0 - 0.35 * params.rho * log_moneyness
    curvature_adjustment = 1.0 + 0.15 * params.sigma * abs(log_moneyness) + 0.05 * params.sigma * math.sqrt(maturity)
    effective_var = max(long_run_var * skew_adjustment * curvature_adjustment, 1e-6)
    return math.sqrt(effective_var)


def price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend: float,
    params: HestonParameters,
    option_type: OptionType,
) -> float:
    vol = effective_volatility(spot, strike, maturity, params)
    return black_scholes.price(spot, strike, maturity, rate, dividend, vol, option_type)
