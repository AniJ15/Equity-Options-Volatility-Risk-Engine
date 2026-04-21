from __future__ import annotations

import math
from datetime import date, timedelta

from equity_options_engine.models import MarketSnapshot, OptionContract, UnderlyingSnapshot
from equity_options_engine.pricing import black_scholes


def load_market_snapshot(symbol: str, source: str = "synthetic", as_of: date | None = None) -> MarketSnapshot:
    as_of = as_of or date.today()
    if source == "yahoo":
        try:
            return _load_from_yahoo(symbol, as_of)
        except Exception:
            return _load_synthetic(symbol, as_of)
    return _load_synthetic(symbol, as_of)


def _load_synthetic(symbol: str, as_of: date) -> MarketSnapshot:
    base_spots = {
        "SPY": 505.0,
        "AAPL": 212.0,
        "MSFT": 428.0,
        "QQQ": 435.0,
        "NVDA": 118.0,
    }
    spot = base_spots.get(symbol.upper(), 100.0)
    underlying = UnderlyingSnapshot(symbol=symbol.upper(), spot=spot, as_of=as_of, risk_free_rate=0.042, dividend_yield=0.01)
    contracts: list[OptionContract] = []
    maturities = [21, 45, 75, 120, 180]
    strike_offsets = [-0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15]

    for maturity_days in maturities:
        expiry = as_of + timedelta(days=maturity_days)
        t = maturity_days / 365.0
        for offset in strike_offsets:
            strike = round(spot * (1.0 + offset), 2)
            smile = 0.18 + 0.12 * abs(offset) + 0.02 * math.sqrt(t)
            for option_type in ("call", "put"):
                theoretical = black_scholes.price(spot, strike, t, underlying.risk_free_rate, underlying.dividend_yield, smile, option_type)
                distortion = 1.0 + (0.12 if offset < -0.08 and option_type == "put" else -0.08 if offset > 0.08 and option_type == "call" else 0.0)
                mid = theoretical * distortion
                bid = max(mid * 0.97, 0.01)
                ask = max(mid * 1.03, bid + 0.01)
                contract_symbol = f"{symbol.upper()}-{expiry.strftime('%Y%m%d')}-{option_type[0].upper()}{int(strike * 100):08d}"
                contracts.append(
                    OptionContract(
                        symbol=contract_symbol,
                        underlying=symbol.upper(),
                        option_type=option_type,
                        strike=strike,
                        expiry=expiry,
                        bid=round(bid, 4),
                        ask=round(ask, 4),
                        last=round(mid, 4),
                        volume=250,
                        open_interest=1200,
                    )
                )
    return MarketSnapshot(underlying=underlying, contracts=contracts)


def _load_from_yahoo(symbol: str, as_of: date) -> MarketSnapshot:
    import yfinance as yf

    ticker = yf.Ticker(symbol)
    history = ticker.history(period="5d")
    if history.empty:
        raise ValueError(f"No price history available for {symbol}")

    spot = float(history["Close"].iloc[-1])
    underlying = UnderlyingSnapshot(symbol=symbol.upper(), spot=spot, as_of=as_of)
    contracts: list[OptionContract] = []
    expiries = ticker.options[:5]
    for expiry_str in expiries:
        chain = ticker.option_chain(expiry_str)
        expiry = date.fromisoformat(expiry_str)
        for option_type, frame in (("call", chain.calls), ("put", chain.puts)):
            for row in frame.itertuples():
                contracts.append(
                    OptionContract(
                        symbol=row.contractSymbol,
                        underlying=symbol.upper(),
                        option_type=option_type,
                        strike=float(row.strike),
                        expiry=expiry,
                        bid=float(row.bid or 0.0),
                        ask=float(row.ask or 0.0),
                        last=float(row.lastPrice or 0.0),
                        volume=int(row.volume or 0),
                        open_interest=int(row.openInterest or 0),
                        implied_vol=float(row.impliedVolatility) if getattr(row, "impliedVolatility", None) else None,
                    )
                )
    return MarketSnapshot(underlying=underlying, contracts=contracts)
