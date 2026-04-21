from __future__ import annotations

import math

from equity_options_engine.math_utils import normal_cdf, normal_pdf
from equity_options_engine.models import Greeks, OptionType


def d1(spot: float, strike: float, maturity: float, rate: float, dividend: float, vol: float) -> float:
    return (
        math.log(spot / strike) + (rate - dividend + 0.5 * vol * vol) * maturity
    ) / (vol * math.sqrt(maturity))


def d2(spot: float, strike: float, maturity: float, rate: float, dividend: float, vol: float) -> float:
    return d1(spot, strike, maturity, rate, dividend, vol) - vol * math.sqrt(maturity)


def price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend: float,
    vol: float,
    option_type: OptionType,
) -> float:
    if maturity <= 0:
        return max(spot - strike, 0.0) if option_type == "call" else max(strike - spot, 0.0)
    if vol <= 0:
        forward = spot * math.exp((rate - dividend) * maturity)
        discounted = math.exp(-rate * maturity)
        intrinsic = max(forward - strike, 0.0) if option_type == "call" else max(strike - forward, 0.0)
        return discounted * intrinsic

    d_1 = d1(spot, strike, maturity, rate, dividend, vol)
    d_2 = d2(spot, strike, maturity, rate, dividend, vol)
    discounted_spot = spot * math.exp(-dividend * maturity)
    discounted_strike = strike * math.exp(-rate * maturity)
    if option_type == "call":
        return discounted_spot * normal_cdf(d_1) - discounted_strike * normal_cdf(d_2)
    return discounted_strike * normal_cdf(-d_2) - discounted_spot * normal_cdf(-d_1)


def greeks(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend: float,
    vol: float,
    option_type: OptionType,
) -> Greeks:
    d_1 = d1(spot, strike, maturity, rate, dividend, vol)
    d_2 = d2(spot, strike, maturity, rate, dividend, vol)
    discounted_spot = math.exp(-dividend * maturity)
    discounted_strike = math.exp(-rate * maturity)
    sqrt_t = math.sqrt(maturity)
    pdf = normal_pdf(d_1)

    delta = discounted_spot * normal_cdf(d_1) if option_type == "call" else discounted_spot * (normal_cdf(d_1) - 1.0)
    gamma = discounted_spot * pdf / (spot * vol * sqrt_t)
    vega = spot * discounted_spot * pdf * sqrt_t / 100.0

    call_theta = (
        -(spot * discounted_spot * pdf * vol) / (2.0 * sqrt_t)
        - rate * strike * discounted_strike * normal_cdf(d_2)
        + dividend * spot * discounted_spot * normal_cdf(d_1)
    ) / 365.0
    if option_type == "call":
        theta = call_theta
        rho = strike * maturity * discounted_strike * normal_cdf(d_2) / 100.0
    else:
        theta = (
            -(spot * discounted_spot * pdf * vol) / (2.0 * sqrt_t)
            + rate * strike * discounted_strike * normal_cdf(-d_2)
            - dividend * spot * discounted_spot * normal_cdf(-d_1)
        ) / 365.0
        rho = -strike * maturity * discounted_strike * normal_cdf(-d_2) / 100.0
    return Greeks(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)


def vega(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend: float,
    vol: float,
) -> float:
    d_1 = d1(spot, strike, maturity, rate, dividend, vol)
    return spot * math.exp(-dividend * maturity) * normal_pdf(d_1) * math.sqrt(maturity)
