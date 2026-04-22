from __future__ import annotations

from equity_options_engine.backtest import run_backtest
from equity_options_engine.calibration import calibrate_heston
from equity_options_engine.data.providers import load_market_snapshot
from equity_options_engine.implied_vol import solve_implied_vol
from equity_options_engine.models import Position, SurfacePoint, WorkflowResult
from equity_options_engine.portfolio import aggregate_risk
from equity_options_engine.signals import detect_mispricings
from equity_options_engine.surface import build_surface
from equity_options_engine.time_utils import time_to_maturity


def run_full_workflow(
    symbol: str = "SPY",
    source: str = "synthetic",
    threshold: float = 0.1,
    api_key: str | None = None,
    csv_path: str | None = None,
) -> WorkflowResult:
    snapshot = load_market_snapshot(symbol=symbol, source=source, api_key=api_key, csv_path=csv_path)
    surface_points: list[SurfacePoint] = []
    spot = snapshot.underlying.spot
    rate = snapshot.underlying.risk_free_rate
    dividend = snapshot.underlying.dividend_yield

    for contract in snapshot.contracts:
        maturity = time_to_maturity(snapshot.underlying.as_of, contract.expiry)
        contract.implied_vol = solve_implied_vol(
            market_price=contract.mid,
            spot=spot,
            strike=contract.strike,
            maturity=maturity,
            rate=rate,
            dividend=dividend,
            option_type=contract.option_type,
            initial_guess=contract.implied_vol or 0.2,
        )
        surface_points.append(
            SurfacePoint(
                strike=contract.strike,
                maturity=maturity,
                implied_vol=contract.implied_vol,
            )
        )

    surface = build_surface(surface_points)
    calibrated = calibrate_heston(snapshot)
    signals = detect_mispricings(snapshot, threshold=threshold, model="heston", heston_params=calibrated)

    demo_positions = [
        Position(contract=signal.contract, quantity=1 if signal.direction == "buy" else -1, entry_price=signal.market_price)
        for signal in signals[:10]
    ]
    portfolio_risk = aggregate_risk(
        demo_positions,
        spot=spot,
        valuation_date=snapshot.underlying.as_of,
        rate=rate,
        dividend=dividend,
    )
    backtest = run_backtest(signals)

    return WorkflowResult(
        snapshot=snapshot,
        surface=surface,
        calibrated_heston=calibrated,
        signals=signals,
        portfolio_risk=portfolio_risk,
        backtest=backtest,
    )
