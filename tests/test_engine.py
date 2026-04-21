from equity_options_engine.data.providers import load_market_snapshot
from equity_options_engine.implied_vol import solve_implied_vol
from equity_options_engine.pipeline import run_full_workflow
from equity_options_engine.pricing import black_scholes
from equity_options_engine.time_utils import time_to_maturity


def test_black_scholes_implied_vol_round_trip():
    market_price = black_scholes.price(100.0, 100.0, 0.5, 0.03, 0.0, 0.25, "call")
    solved = solve_implied_vol(market_price, 100.0, 100.0, 0.5, 0.03, 0.0, "call")
    assert abs(solved - 0.25) < 1e-4


def test_synthetic_provider_returns_contracts():
    snapshot = load_market_snapshot("SPY", source="synthetic")
    assert snapshot.underlying.symbol == "SPY"
    assert len(snapshot.contracts) > 10


def test_full_workflow_smoke():
    result = run_full_workflow(symbol="AAPL", source="synthetic", threshold=0.05)
    assert result.snapshot.contracts
    assert result.surface.strikes
    assert result.surface.maturities
    assert result.calibrated_heston.kappa > 0
