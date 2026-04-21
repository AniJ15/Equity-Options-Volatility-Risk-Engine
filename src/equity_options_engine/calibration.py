from __future__ import annotations

from itertools import product

from equity_options_engine.math_utils import mean
from equity_options_engine.models import HestonParameters, MarketSnapshot
from equity_options_engine.pricing import heston
from equity_options_engine.time_utils import time_to_maturity


def calibrate_heston(snapshot: MarketSnapshot) -> HestonParameters:
    rate = snapshot.underlying.risk_free_rate
    dividend = snapshot.underlying.dividend_yield
    spot = snapshot.underlying.spot
    contracts = snapshot.contracts[: min(len(snapshot.contracts), 20)]

    if not contracts:
        return HestonParameters(kappa=2.0, theta=0.04, sigma=0.3, rho=-0.5, v0=0.04)

    observed_var = [(contract.implied_vol or 0.2) ** 2 for contract in contracts]
    base_theta = max(mean(observed_var), 0.01)

    candidates = product(
        [0.8, 1.5, 2.5, 4.0],
        [base_theta * 0.8, base_theta, base_theta * 1.2],
        [0.2, 0.35, 0.5],
        [-0.8, -0.5, -0.2],
        [base_theta * 0.8, base_theta, base_theta * 1.2],
    )

    best_params = None
    best_error = float("inf")
    for candidate in candidates:
        params = HestonParameters(*candidate)
        error = 0.0
        for contract in contracts:
            maturity = time_to_maturity(snapshot.underlying.as_of, contract.expiry)
            model_price = heston.price(spot, contract.strike, maturity, rate, dividend, params, contract.option_type)
            error += (model_price - contract.mid) ** 2
        if error < best_error:
            best_error = error
            best_params = params

    return best_params or HestonParameters(kappa=2.0, theta=0.04, sigma=0.3, rho=-0.5, v0=0.04)
