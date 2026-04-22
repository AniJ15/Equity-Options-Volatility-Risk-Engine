from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import date

from equity_options_engine.evaluation import COVID_STRESS_DATES, run_historical_pricing_study
from equity_options_engine.pipeline import run_full_workflow


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Equity Options Volatility & Risk Engine")
    subparsers = parser.add_subparsers(dest="command", required=False)

    run_parser = subparsers.add_parser("run", help="Run a single-date workflow.")
    run_parser.add_argument("--symbol", default="SPY", help="Underlying ticker symbol.")
    run_parser.add_argument("--source", default="synthetic", choices=["synthetic", "yahoo", "alpha_vantage", "csv"], help="Market data source.")
    run_parser.add_argument("--threshold", type=float, default=0.1, help="Relative mispricing threshold.")
    run_parser.add_argument("--top", type=int, default=10, help="Number of signals to print.")
    run_parser.add_argument("--json", action="store_true", help="Emit full JSON output.")
    run_parser.add_argument("--api-key", default=None, help="API key for real market data providers.")
    run_parser.add_argument("--csv-path", default=None, help="Path to a local options-chain CSV file.")

    study_parser = subparsers.add_parser("study", help="Run a historical pricing-accuracy study.")
    study_parser.add_argument("--symbols", nargs="+", default=["SPY", "AAPL", "MSFT", "QQQ", "IWM"], help="Underlying symbols to study.")
    study_parser.add_argument("--source", default="csv", choices=["alpha_vantage", "csv"], help="Historical market data source.")
    study_parser.add_argument("--api-key", default=None, help="API key for the historical data source.")
    study_parser.add_argument("--csv-path", default=None, help="Path to a local historical options CSV file.")
    study_parser.add_argument("--dates", nargs="+", help="Explicit YYYY-MM-DD study dates.")
    study_parser.add_argument("--covid-2020", action="store_true", help="Use predefined COVID stress dates in 2020.")
    study_parser.add_argument("--all-dates", action="store_true", help="Use every trading date available in the source dataset.")
    study_parser.add_argument("--min-contracts", type=int, default=50000, help="Minimum contract count required for the study.")
    study_parser.add_argument("--json", action="store_true", help="Emit JSON output.")

    return parser


def main() -> None:
    parser = build_parser()
    argv = sys.argv[1:]
    if not argv or argv[0].startswith("-"):
        argv = ["run", *argv]
    args = parser.parse_args(argv)
    command = args.command or "run"
    if command == "study":
        _run_study(args)
        return
    _run_snapshot(args)


def _run_snapshot(args: argparse.Namespace) -> None:
    result = run_full_workflow(
        symbol=args.symbol,
        source=args.source,
        threshold=args.threshold,
        api_key=args.api_key,
        csv_path=args.csv_path,
    )

    if args.json:
        payload = {
            "underlying": asdict(result.snapshot.underlying),
            "contracts": [asdict(contract) for contract in result.snapshot.contracts[:20]],
            "surface": result.surface.to_dict(),
            "calibrated_heston": result.calibrated_heston.as_dict(),
            "signals": [
                {
                    "symbol": signal.contract.symbol,
                    "direction": signal.direction,
                    "market_price": signal.market_price,
                    "model_price": signal.model_price,
                    "relative_error": signal.relative_error,
                }
                for signal in result.signals
            ],
            "portfolio_risk": asdict(result.portfolio_risk),
            "backtest": asdict(result.backtest),
        }
        print(json.dumps(payload, indent=2, default=str))
        return

    print(f"Underlying: {result.snapshot.underlying.symbol} @ {result.snapshot.underlying.spot:.2f}")
    print("Calibrated Heston:", result.calibrated_heston.as_dict())
    print(
        "Portfolio risk:",
        {
            "delta": round(result.portfolio_risk.net_delta, 4),
            "gamma": round(result.portfolio_risk.net_gamma, 4),
            "vega": round(result.portfolio_risk.net_vega, 4),
            "theta": round(result.portfolio_risk.net_theta, 4),
            "rho": round(result.portfolio_risk.net_rho, 4),
        },
    )
    print(
        "Backtest:",
        {
            "trades": len(result.backtest.trades),
            "total_pnl": round(result.backtest.total_pnl, 4),
            "win_rate": round(result.backtest.win_rate, 4),
            "sharpe_ratio": round(result.backtest.sharpe_ratio, 4),
        },
    )
    print("Top signals:")
    for signal in result.signals[: args.top]:
        print(
            f"  {signal.contract.symbol} {signal.direction.upper()} "
            f"market={signal.market_price:.4f} model={signal.model_price:.4f} "
            f"error={signal.relative_error:.2%}"
        )


def _run_study(args: argparse.Namespace) -> None:
    dates = _resolve_study_dates(args)
    result = run_historical_pricing_study(
        symbols=[symbol.upper() for symbol in args.symbols],
        dates=dates,
        source=args.source,
        api_key=args.api_key,
        csv_path=args.csv_path,
    )
    if result.total_contracts < args.min_contracts:
        raise SystemExit(
            f"Historical study returned {result.total_contracts} contracts, below the required minimum of {args.min_contracts}."
        )

    if args.json:
        print(json.dumps(asdict(result), indent=2, default=str))
        return

    print(f"Historical study source: {result.source}")
    print(f"Symbols: {', '.join(result.symbols)}")
    if result.dates:
        print(f"Dates: {result.dates[0].isoformat()} to {result.dates[-1].isoformat()} ({len(result.dates)} sessions)")
    print(f"Total contracts: {result.total_contracts}")
    for model_name, metrics in (
        ("Black-Scholes", result.aggregate_black_scholes),
        ("Binomial", result.aggregate_binomial),
        ("Heston", result.aggregate_heston),
    ):
        print(
            model_name,
            {
                "contracts": metrics.contract_count,
                "mae": round(metrics.mae, 6),
                "rmse": round(metrics.rmse, 6),
                "mape": round(metrics.mape, 6),
                "within_5pct": round(metrics.within_5pct, 4),
                "within_10pct": round(metrics.within_10pct, 4),
            },
        )


def _resolve_study_dates(args: argparse.Namespace) -> list[date] | None:
    if args.dates:
        return [date.fromisoformat(value) for value in args.dates]
    if args.all_dates:
        return None
    if args.covid_2020:
        return COVID_STRESS_DATES
    if args.source == "csv":
        return None
    raise ValueError("No study dates supplied.")


if __name__ == "__main__":
    main()
