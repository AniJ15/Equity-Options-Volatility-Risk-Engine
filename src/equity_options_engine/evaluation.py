from __future__ import annotations

import math
from datetime import date

from equity_options_engine.calibration import calibrate_heston
from equity_options_engine.data.providers import load_market_snapshot
from equity_options_engine.implied_vol import solve_implied_vol
from equity_options_engine.models import (
    HistoricalStudyResult,
    HistoricalStudySlice,
    MarketSnapshot,
    PricingAccuracyMetrics,
)
from equity_options_engine.pricing import binomial, black_scholes, heston
from equity_options_engine.time_utils import time_to_maturity


COVID_STRESS_DATES = [
    date(2020, 2, 24),
    date(2020, 2, 27),
    date(2020, 3, 9),
    date(2020, 3, 12),
    date(2020, 3, 16),
    date(2020, 3, 18),
    date(2020, 3, 20),
    date(2020, 3, 23),
    date(2020, 3, 24),
    date(2020, 3, 26),
    date(2020, 4, 1),
    date(2020, 4, 6),
]


def run_historical_pricing_study(
    symbols: list[str],
    dates: list[date],
    source: str,
    api_key: str | None = None,
) -> HistoricalStudyResult:
    slices: list[HistoricalStudySlice] = []
    bs_errors: list[float] = []
    bs_rel_errors: list[float] = []
    bt_errors: list[float] = []
    bt_rel_errors: list[float] = []
    hs_errors: list[float] = []
    hs_rel_errors: list[float] = []
    total_contracts = 0

    for symbol in symbols:
        for as_of in dates:
            snapshot = load_market_snapshot(symbol=symbol, source=source, as_of=as_of, api_key=api_key)
            prepared = _prepare_snapshot(snapshot)
            if not prepared.contracts:
                continue
            total_contracts += len(prepared.contracts)
            slice_result, slice_errors = evaluate_snapshot_models(prepared)
            slices.append(slice_result)
            bs_errors.extend(slice_errors["black_scholes"])
            bs_rel_errors.extend(slice_errors["black_scholes_rel"])
            bt_errors.extend(slice_errors["binomial"])
            bt_rel_errors.extend(slice_errors["binomial_rel"])
            hs_errors.extend(slice_errors["heston"])
            hs_rel_errors.extend(slice_errors["heston_rel"])

    return HistoricalStudyResult(
        source=source,
        symbols=symbols,
        dates=dates,
        total_contracts=total_contracts,
        slices=slices,
        aggregate_black_scholes=_metrics_from_errors(bs_errors, bs_rel_errors),
        aggregate_binomial=_metrics_from_errors(bt_errors, bt_rel_errors),
        aggregate_heston=_metrics_from_errors(hs_errors, hs_rel_errors),
    )


def evaluate_snapshot_models(snapshot: MarketSnapshot) -> tuple[HistoricalStudySlice, dict[str, list[float]]]:
    spot = snapshot.underlying.spot
    rate = snapshot.underlying.risk_free_rate
    dividend = snapshot.underlying.dividend_yield
    heston_params = calibrate_heston(snapshot)

    errors = {
        "black_scholes": [],
        "black_scholes_rel": [],
        "binomial": [],
        "binomial_rel": [],
        "heston": [],
        "heston_rel": [],
    }

    for contract in snapshot.contracts:
        maturity = time_to_maturity(snapshot.underlying.as_of, contract.expiry)
        market_price = contract.mid
        sigma = contract.implied_vol or solve_implied_vol(
            market_price=market_price,
            spot=spot,
            strike=contract.strike,
            maturity=maturity,
            rate=rate,
            dividend=dividend,
            option_type=contract.option_type,
        )
        contract.implied_vol = sigma

        bs_price = black_scholes.price(spot, contract.strike, maturity, rate, dividend, sigma, contract.option_type)
        bt_price = binomial.price(spot, contract.strike, maturity, rate, dividend, sigma, contract.option_type, american=True)
        hs_price = heston.price(spot, contract.strike, maturity, rate, dividend, heston_params, contract.option_type)

        _append_error(errors["black_scholes"], errors["black_scholes_rel"], bs_price, market_price)
        _append_error(errors["binomial"], errors["binomial_rel"], bt_price, market_price)
        _append_error(errors["heston"], errors["heston_rel"], hs_price, market_price)

    return (
        HistoricalStudySlice(
            symbol=snapshot.underlying.symbol,
            as_of=snapshot.underlying.as_of,
            contract_count=len(snapshot.contracts),
            black_scholes=_metrics_from_errors(errors["black_scholes"], errors["black_scholes_rel"]),
            binomial=_metrics_from_errors(errors["binomial"], errors["binomial_rel"]),
            heston=_metrics_from_errors(errors["heston"], errors["heston_rel"]),
        ),
        errors,
    )


def _prepare_snapshot(snapshot: MarketSnapshot) -> MarketSnapshot:
    filtered = []
    for contract in snapshot.contracts:
        if contract.bid <= 0 and contract.ask <= 0 and contract.last <= 0:
            continue
        if contract.strike <= 0:
            continue
        if contract.expiry <= snapshot.underlying.as_of:
            continue
        filtered.append(contract)
    snapshot.contracts = filtered
    return snapshot


def _append_error(abs_errors: list[float], rel_errors: list[float], model_price: float, market_price: float) -> None:
    abs_error = abs(model_price - market_price)
    abs_errors.append(abs_error)
    base = abs(market_price) if abs(market_price) > 1e-8 else 1.0
    rel_errors.append(abs_error / base)


def _metrics_from_errors(abs_errors: list[float], rel_errors: list[float]) -> PricingAccuracyMetrics:
    count = len(abs_errors)
    if count == 0:
        return PricingAccuracyMetrics(contract_count=0, mae=0.0, rmse=0.0, mape=0.0, within_5pct=0.0, within_10pct=0.0)

    mae = sum(abs_errors) / count
    rmse = math.sqrt(sum(error * error for error in abs_errors) / count)
    mape = sum(rel_errors) / count
    within_5pct = sum(1 for error in rel_errors if error <= 0.05) / count
    within_10pct = sum(1 for error in rel_errors if error <= 0.10) / count
    return PricingAccuracyMetrics(
        contract_count=count,
        mae=mae,
        rmse=rmse,
        mape=mape,
        within_5pct=within_5pct,
        within_10pct=within_10pct,
    )
