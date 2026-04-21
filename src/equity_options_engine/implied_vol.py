from __future__ import annotations

from equity_options_engine.math_utils import clamp
from equity_options_engine.models import OptionType
from equity_options_engine.pricing import black_scholes


def solve_implied_vol(
    market_price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend: float,
    option_type: OptionType,
    initial_guess: float = 0.2,
    tolerance: float = 1e-6,
    max_iterations: int = 100,
) -> float:
    vol = clamp(initial_guess, 1e-4, 5.0)
    for _ in range(max_iterations):
        model_price = black_scholes.price(spot, strike, maturity, rate, dividend, vol, option_type)
        diff = model_price - market_price
        if abs(diff) < tolerance:
            return vol
        vega = black_scholes.vega(spot, strike, maturity, rate, dividend, vol)
        if vega < 1e-8:
            break
        vol = clamp(vol - diff / vega, 1e-4, 5.0)

    low, high = 1e-4, 5.0
    for _ in range(max_iterations):
        mid = 0.5 * (low + high)
        model_price = black_scholes.price(spot, strike, maturity, rate, dividend, mid, option_type)
        if abs(model_price - market_price) < tolerance:
            return mid
        if model_price > market_price:
            high = mid
        else:
            low = mid
    return 0.5 * (low + high)
