from __future__ import annotations

from equity_options_engine.math_utils import mean, stddev
from equity_options_engine.models import BacktestResult, BacktestTrade, MispricingSignal


def run_backtest(signals: list[MispricingSignal], convergence_factor: float = 0.5) -> BacktestResult:
    trades: list[BacktestTrade] = []
    pnl_values: list[float] = []

    for signal in signals:
        spread = signal.model_price - signal.market_price
        expected_convergence = abs(spread) * convergence_factor
        if signal.direction == "buy":
            entry_price = signal.market_price
            exit_price = signal.market_price + expected_convergence
            pnl = exit_price - entry_price
        else:
            entry_price = signal.market_price
            exit_price = max(signal.market_price - expected_convergence, 0.0)
            pnl = entry_price - exit_price

        trades.append(
            BacktestTrade(
                contract_symbol=signal.contract.symbol,
                direction=signal.direction,
                entry_price=entry_price,
                exit_price=exit_price,
                pnl=pnl,
            )
        )
        pnl_values.append(pnl)

    total_pnl = sum(pnl_values)
    average_pnl = mean(pnl_values)
    wins = sum(1 for pnl in pnl_values if pnl > 0)
    win_rate = wins / len(pnl_values) if pnl_values else 0.0
    volatility = stddev(pnl_values)
    sharpe = average_pnl / volatility if volatility > 1e-8 else 0.0

    return BacktestResult(
        trades=trades,
        total_pnl=total_pnl,
        average_pnl=average_pnl,
        win_rate=win_rate,
        sharpe_ratio=sharpe,
    )
