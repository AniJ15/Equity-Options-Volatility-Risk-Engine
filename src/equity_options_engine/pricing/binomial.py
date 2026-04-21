from __future__ import annotations

import math

from equity_options_engine.models import OptionType


def price(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    dividend: float,
    vol: float,
    option_type: OptionType,
    steps: int = 200,
    american: bool = False,
) -> float:
    steps = max(steps, 1)
    dt = maturity / steps
    if dt <= 0:
        return max(spot - strike, 0.0) if option_type == "call" else max(strike - spot, 0.0)

    up = math.exp(vol * math.sqrt(dt))
    down = 1.0 / up
    growth = math.exp((rate - dividend) * dt)
    prob = (growth - down) / (up - down)
    prob = min(max(prob, 0.0), 1.0)
    discount = math.exp(-rate * dt)

    values = []
    for i in range(steps + 1):
        underlying = spot * (up ** (steps - i)) * (down ** i)
        intrinsic = max(underlying - strike, 0.0) if option_type == "call" else max(strike - underlying, 0.0)
        values.append(intrinsic)

    for step in range(steps - 1, -1, -1):
        next_values = []
        for i in range(step + 1):
            continuation = discount * (prob * values[i] + (1.0 - prob) * values[i + 1])
            if american:
                underlying = spot * (up ** (step - i)) * (down ** i)
                exercise = max(underlying - strike, 0.0) if option_type == "call" else max(strike - underlying, 0.0)
                next_values.append(max(continuation, exercise))
            else:
                next_values.append(continuation)
        values = next_values
    return values[0]
