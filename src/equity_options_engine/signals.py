from __future__ import annotations

from equity_options_engine.models import HestonParameters, MarketSnapshot, MispricingSignal
from equity_options_engine.pricing import black_scholes, heston
from equity_options_engine.time_utils import time_to_maturity


def detect_mispricings(
    snapshot: MarketSnapshot,
    threshold: float = 0.1,
    model: str = "heston",
    heston_params: HestonParameters | None = None,
) -> list[MispricingSignal]:
    signals: list[MispricingSignal] = []
    spot = snapshot.underlying.spot
    rate = snapshot.underlying.risk_free_rate
    dividend = snapshot.underlying.dividend_yield

    for contract in snapshot.contracts:
        maturity = time_to_maturity(snapshot.underlying.as_of, contract.expiry)
        if model == "heston" and heston_params is not None:
            model_price = heston.price(spot, contract.strike, maturity, rate, dividend, heston_params, contract.option_type)
        else:
            sigma = contract.implied_vol or 0.2
            model_price = black_scholes.price(spot, contract.strike, maturity, rate, dividend, sigma, contract.option_type)

        market_price = contract.mid
        if market_price <= 0:
            continue
        relative_error = (model_price - market_price) / market_price
        if abs(relative_error) >= threshold:
            signals.append(
                MispricingSignal(
                    contract=contract,
                    market_price=market_price,
                    model_price=model_price,
                    relative_error=relative_error,
                    direction="buy" if model_price > market_price else "sell",
                )
            )

    return sorted(signals, key=lambda signal: abs(signal.relative_error), reverse=True)
