from __future__ import annotations

import bisect

from equity_options_engine.models import SurfaceGrid, SurfacePoint, unique_sorted


def build_surface(points: list[SurfacePoint], strike_points: int = 10, maturity_points: int = 8) -> SurfaceGrid:
    if not points:
        return SurfaceGrid(strikes=[], maturities=[], values=[])

    strikes = unique_sorted(point.strike for point in points)
    maturities = unique_sorted(point.maturity for point in points)
    strike_grid = _resample(strikes, strike_points)
    maturity_grid = _resample(maturities, maturity_points)

    values: list[list[float]] = []
    for maturity in maturity_grid:
        row = []
        for strike in strike_grid:
            row.append(_interpolate(points, strike, maturity))
        values.append(row)
    return SurfaceGrid(strikes=strike_grid, maturities=maturity_grid, values=values)


def interpolate_surface(surface: SurfaceGrid, strike: float, maturity: float) -> float:
    if not surface.strikes or not surface.maturities or not surface.values:
        return 0.0

    strike = max(min(strike, surface.strikes[-1]), surface.strikes[0])
    maturity = max(min(maturity, surface.maturities[-1]), surface.maturities[0])

    i_low, i_high, strike_weight = _bracket(surface.strikes, strike)
    j_low, j_high, maturity_weight = _bracket(surface.maturities, maturity)

    q11 = surface.values[j_low][i_low]
    q21 = surface.values[j_low][i_high]
    q12 = surface.values[j_high][i_low]
    q22 = surface.values[j_high][i_high]

    lower = q11 * (1.0 - strike_weight) + q21 * strike_weight
    upper = q12 * (1.0 - strike_weight) + q22 * strike_weight
    return lower * (1.0 - maturity_weight) + upper * maturity_weight


def _resample(values: list[float], target_points: int) -> list[float]:
    if len(values) <= target_points:
        return values
    lower = values[0]
    upper = values[-1]
    step = (upper - lower) / (target_points - 1)
    return [lower + idx * step for idx in range(target_points)]


def _interpolate(points: list[SurfacePoint], strike: float, maturity: float) -> float:
    weighted_total = 0.0
    weight_sum = 0.0
    for point in points:
        distance = ((point.strike - strike) / max(strike, 1.0)) ** 2 + (point.maturity - maturity) ** 2
        if distance < 1e-12:
            return point.implied_vol
        weight = 1.0 / distance
        weighted_total += weight * point.implied_vol
        weight_sum += weight
    return weighted_total / weight_sum if weight_sum else 0.0


def _bracket(values: list[float], target: float) -> tuple[int, int, float]:
    if len(values) == 1:
        return 0, 0, 0.0
    index = bisect.bisect_left(values, target)
    if index <= 0:
        return 0, 0, 0.0
    if index >= len(values):
        last = len(values) - 1
        return last, last, 0.0
    low = index - 1
    high = index
    lower_value = values[low]
    upper_value = values[high]
    if upper_value == lower_value:
        return low, high, 0.0
    weight = (target - lower_value) / (upper_value - lower_value)
    return low, high, weight
