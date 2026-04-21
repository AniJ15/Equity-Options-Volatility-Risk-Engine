from __future__ import annotations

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
