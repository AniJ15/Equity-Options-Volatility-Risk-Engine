from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from equity_options_engine.pipeline import run_full_workflow


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Equity Options Volatility & Risk Engine")
    parser.add_argument("--symbol", default="SPY", help="Underlying ticker symbol.")
    parser.add_argument("--source", default="synthetic", choices=["synthetic", "yahoo"], help="Market data source.")
    parser.add_argument("--threshold", type=float, default=0.1, help="Relative mispricing threshold.")
    parser.add_argument("--top", type=int, default=10, help="Number of signals to print.")
    parser.add_argument("--json", action="store_true", help="Emit full JSON output.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = run_full_workflow(symbol=args.symbol, source=args.source, threshold=args.threshold)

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


if __name__ == "__main__":
    main()
