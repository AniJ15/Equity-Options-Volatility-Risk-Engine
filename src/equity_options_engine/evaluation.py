from __future__ import annotations

import hashlib
import math
from datetime import date

from equity_options_engine.calibration import calibrate_heston
from equity_options_engine.data.providers import load_market_snapshot, stream_csv_market_snapshots
from equity_options_engine.implied_vol import solve_implied_vol
from equity_options_engine.models import (
    HistoricalStudyResult,
    HistoricalStudySlice,
    MarketSnapshot,
    PricingAccuracyMetrics,
    SurfacePoint,
)
from equity_options_engine.pricing import binomial, black_scholes, heston
from equity_options_engine.surface import build_surface, interpolate_surface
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


MIN_OPTION_PRICE = 0.50
MIN_OPEN_INTEREST = 100
MAX_SPREAD_RATIO = 0.25
MAX_ABSOLUTE_SPREAD = 2.50
MIN_DTE = 7.0 / 365.0
MAX_DTE = 2.0
TRAIN_SPLIT = 0.8
SURFACE_STRIKE_POINTS = 25
SURFACE_MATURITY_POINTS = 20
BINOMIAL_STEPS = 20


def run_historical_pricing_study(
    symbols: list[str],
    dates: list[date] | None,
    source: str,
    api_key: str | None = None,
    csv_path: str | None = None,
) -> HistoricalStudyResult:
    slices: list[HistoricalStudySlice] = []
    bs_errors: list[float] = []
    bs_rel_errors: list[float] = []
    bt_errors: list[float] = []
    bt_rel_errors: list[float] = []
    hs_errors: list[float] = []
    hs_rel_errors: list[float] = []
    total_contracts = 0
    processed_dates: list[date] = []

    for symbol in symbols:
        snapshots = _iter_snapshots(symbol, dates, source, api_key=api_key, csv_path=csv_path)
        for snapshot in snapshots:
            slice_result, slice_errors = evaluate_snapshot_models(snapshot)
            if slice_result.contract_count == 0:
                continue
            processed_dates.append(snapshot.underlying.as_of)
            total_contracts += slice_result.contract_count
            slices.append(slice_result)
            bs_errors.extend(slice_errors["black_scholes"])
            bs_rel_errors.extend(slice_errors["black_scholes_rel"])
            bt_errors.extend(slice_errors["binomial"])
            bt_rel_errors.extend(slice_errors["binomial_rel"])
            hs_errors.extend(slice_errors["heston"])
            hs_rel_errors.extend(slice_errors["heston_rel"])

    output_dates = sorted({*processed_dates}) if processed_dates else (dates or [])
    return HistoricalStudyResult(
        source=source,
        symbols=symbols,
        dates=output_dates,
        total_contracts=total_contracts,
        slices=slices,
        aggregate_black_scholes=_metrics_from_errors(bs_errors, bs_rel_errors),
        aggregate_binomial=_metrics_from_errors(bt_errors, bt_rel_errors),
        aggregate_heston=_metrics_from_errors(hs_errors, hs_rel_errors),
    )


def evaluate_snapshot_models(snapshot: MarketSnapshot) -> tuple[HistoricalStudySlice, dict[str, list[float]]]:
    filtered = _prepare_snapshot(snapshot)
    training_contracts, test_contracts = _split_train_test(filtered)
    training_points = _training_surface_points(filtered.underlying, training_contracts)
    if len(training_points) < 2 or not test_contracts:
        return _empty_slice(filtered), _empty_errors()

    surface = build_surface(
        training_points,
        strike_points=min(SURFACE_STRIKE_POINTS, len({point.strike for point in training_points})),
        maturity_points=min(SURFACE_MATURITY_POINTS, len({point.maturity for point in training_points})),
    )
    heston_params = calibrate_heston(
        MarketSnapshot(
            underlying=filtered.underlying,
            contracts=_representative_calibration_set(training_contracts),
        )
    )

    spot = filtered.underlying.spot
    rate = filtered.underlying.risk_free_rate
    dividend = filtered.underlying.dividend_yield
    errors = _empty_errors()

    for contract in test_contracts:
        maturity = time_to_maturity(filtered.underlying.as_of, contract.expiry)
        sigma = interpolate_surface(surface, contract.strike, maturity)
        if sigma <= 0:
            continue
        market_price = contract.mid
        bs_price = black_scholes.price(spot, contract.strike, maturity, rate, dividend, sigma, contract.option_type)
        bt_price = binomial.price(
            spot,
            contract.strike,
            maturity,
            rate,
            dividend,
            sigma,
            contract.option_type,
            steps=BINOMIAL_STEPS,
            american=True,
        )
        hs_price = heston.price(spot, contract.strike, maturity, rate, dividend, heston_params, contract.option_type)
        _append_error(errors["black_scholes"], errors["black_scholes_rel"], bs_price, market_price)
        _append_error(errors["binomial"], errors["binomial_rel"], bt_price, market_price)
        _append_error(errors["heston"], errors["heston_rel"], hs_price, market_price)

    contract_count = len(errors["black_scholes"])
    if contract_count == 0:
        return _empty_slice(filtered), errors

    return (
        HistoricalStudySlice(
            symbol=filtered.underlying.symbol,
            as_of=filtered.underlying.as_of,
            contract_count=contract_count,
            black_scholes=_metrics_from_errors(errors["black_scholes"], errors["black_scholes_rel"]),
            binomial=_metrics_from_errors(errors["binomial"], errors["binomial_rel"]),
            heston=_metrics_from_errors(errors["heston"], errors["heston_rel"]),
        ),
        errors,
    )


def _iter_snapshots(
    symbol: str,
    dates: list[date] | None,
    source: str,
    api_key: str | None,
    csv_path: str | None,
):
    if source == "csv" and csv_path:
        date_filter = set(dates) if dates else None
        yield from stream_csv_market_snapshots(symbol=symbol, csv_path=csv_path, dates=date_filter)
        return
    for as_of in dates or []:
        yield load_market_snapshot(symbol=symbol, source=source, as_of=as_of, api_key=api_key, csv_path=csv_path)


def _prepare_snapshot(snapshot: MarketSnapshot) -> MarketSnapshot:
    filtered = []
    for contract in snapshot.contracts:
        maturity = time_to_maturity(snapshot.underlying.as_of, contract.expiry)
        if contract.bid <= 0 or contract.ask <= 0:
            continue
        if contract.strike <= 0:
            continue
        if contract.expiry <= snapshot.underlying.as_of:
            continue
        if maturity < MIN_DTE or maturity > MAX_DTE:
            continue
        mid = contract.mid
        spread = contract.ask - contract.bid
        if mid < MIN_OPTION_PRICE:
            continue
        if spread <= 0:
            continue
        if spread > MAX_ABSOLUTE_SPREAD:
            continue
        if spread / max(mid, 1e-8) > MAX_SPREAD_RATIO:
            continue
        if contract.volume < 1 and contract.open_interest < MIN_OPEN_INTEREST:
            continue
        filtered.append(contract)
    snapshot.contracts = filtered
    return snapshot


def _split_train_test(snapshot: MarketSnapshot) -> tuple[list, list]:
    training = []
    test = []
    for index, contract in enumerate(snapshot.contracts):
        bucket = _stable_bucket(contract.symbol)
        if bucket < TRAIN_SPLIT:
            training.append(contract)
        else:
            test.append(contract)
    if not training or not test:
        midpoint = max(1, int(len(snapshot.contracts) * TRAIN_SPLIT))
        training = snapshot.contracts[:midpoint]
        test = snapshot.contracts[midpoint:]
    return training, test


def _training_surface_points(underlying, contracts: list) -> list[SurfacePoint]:
    points: list[SurfacePoint] = []
    for contract in contracts:
        sigma = contract.implied_vol
        if sigma is None or sigma <= 0:
            maturity = time_to_maturity(underlying.as_of, contract.expiry)
            sigma = solve_implied_vol(
                market_price=contract.mid,
                spot=underlying.spot,
                strike=contract.strike,
                maturity=maturity,
                rate=underlying.risk_free_rate,
                dividend=underlying.dividend_yield,
                option_type=contract.option_type,
            )
            contract.implied_vol = sigma
        if sigma is None or sigma <= 0:
            continue
        maturity = time_to_maturity(underlying.as_of, contract.expiry)
        points.append(
            SurfacePoint(
                strike=contract.strike,
                maturity=maturity,
                implied_vol=sigma,
            )
        )
    return points


def _representative_calibration_set(contracts: list) -> list:
    usable = [contract for contract in contracts if contract.implied_vol is not None and contract.implied_vol > 0]
    if len(usable) <= 60:
        return usable
    usable.sort(key=lambda contract: (contract.expiry, contract.strike))
    step = len(usable) / 60.0
    return [usable[min(int(idx * step), len(usable) - 1)] for idx in range(60)]


def _stable_bucket(value: str) -> float:
    digest = hashlib.md5(value.encode("utf-8")).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF


def _empty_errors() -> dict[str, list[float]]:
    return {
        "black_scholes": [],
        "black_scholes_rel": [],
        "binomial": [],
        "binomial_rel": [],
        "heston": [],
        "heston_rel": [],
    }


def _empty_slice(snapshot: MarketSnapshot) -> HistoricalStudySlice:
    empty = PricingAccuracyMetrics(contract_count=0, mae=0.0, rmse=0.0, mape=0.0, within_5pct=0.0, within_10pct=0.0)
    return HistoricalStudySlice(
        symbol=snapshot.underlying.symbol,
        as_of=snapshot.underlying.as_of,
        contract_count=0,
        black_scholes=empty,
        binomial=empty,
        heston=empty,
    )


def _append_error(abs_errors: list[float], rel_errors: list[float], model_price: float, market_price: float) -> None:
    abs_error = abs(model_price - market_price)
    abs_errors.append(abs_error)
    rel_errors.append(abs_error / abs(market_price))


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
