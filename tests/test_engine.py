from datetime import date
from pathlib import Path

from equity_options_engine.data.providers import load_market_snapshot
from equity_options_engine.evaluation import run_historical_pricing_study
from equity_options_engine.implied_vol import solve_implied_vol
from equity_options_engine.pipeline import run_full_workflow
from equity_options_engine.pricing import black_scholes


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


def test_historical_study_smoke():
    result = run_historical_pricing_study(
        symbols=["SPY"],
        dates=[date(2020, 3, 16), date(2020, 3, 23)],
        source="synthetic",
    )
    assert result.total_contracts > 0
    assert result.aggregate_black_scholes.contract_count == result.total_contracts
    assert result.aggregate_heston.contract_count == result.total_contracts


def test_csv_provider_and_study():
    csv_path = Path(__file__).parent / "fixtures" / "historical_options_fixture.csv"
    snapshot = load_market_snapshot("SPY", source="csv", as_of=date(2020, 3, 16), csv_path=str(csv_path))
    assert snapshot.underlying.spot == 238.47
    assert len(snapshot.contracts) == 4

    result = run_historical_pricing_study(
        symbols=["SPY"],
        dates=[date(2020, 3, 16), date(2020, 3, 23)],
        source="csv",
        csv_path=str(csv_path),
    )
    assert result.total_contracts > 0
    assert result.aggregate_binomial.contract_count == result.total_contracts
