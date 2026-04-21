from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable
from datetime import date, timedelta
from urllib.parse import urlencode
from urllib.request import urlopen

from equity_options_engine.models import MarketSnapshot, OptionContract, UnderlyingSnapshot
from equity_options_engine.pricing import black_scholes


def load_market_snapshot(
    symbol: str,
    source: str = "synthetic",
    as_of: date | None = None,
    api_key: str | None = None,
) -> MarketSnapshot:
    as_of = as_of or date.today()
    if source == "alpha_vantage":
        return _load_from_alpha_vantage(symbol, as_of, api_key=api_key or os.getenv("ALPHA_VANTAGE_API_KEY"))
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


def _load_from_alpha_vantage(symbol: str, as_of: date, api_key: str | None) -> MarketSnapshot:
    if not api_key:
        raise ValueError("Alpha Vantage requires an API key. Set ALPHA_VANTAGE_API_KEY or pass api_key explicitly.")

    query = urlencode(
        {
            "function": "HISTORICAL_OPTIONS",
            "symbol": symbol.upper(),
            "date": as_of.isoformat(),
            "datatype": "json",
            "apikey": api_key,
        }
    )
    payload = _fetch_json(f"https://www.alphavantage.co/query?{query}")
    if "Information" in payload or "Note" in payload or "Error Message" in payload:
        message = payload.get("Information") or payload.get("Note") or payload.get("Error Message")
        raise ValueError(f"Alpha Vantage request failed for {symbol} on {as_of}: {message}")

    rows = _extract_records(payload)
    if not rows:
        raise ValueError(f"No historical options records returned for {symbol} on {as_of}")

    spot = _extract_underlying_price(rows)
    if spot is None:
        spot = _load_alpha_vantage_underlying_close(symbol, as_of, api_key)
    underlying = UnderlyingSnapshot(symbol=symbol.upper(), spot=spot, as_of=as_of)
    contracts = [_contract_from_row(row, symbol.upper()) for row in rows]
    return MarketSnapshot(underlying=underlying, contracts=contracts)


def _fetch_json(url: str) -> dict:
    with urlopen(url) as response:
        return json.loads(response.read().decode("utf-8"))


def _extract_records(payload: dict) -> list[dict]:
    for key in ("data", "options", "contracts", "results", "option_chain"):
        value = payload.get(key)
        if isinstance(value, list):
            return [row for row in value if isinstance(row, dict)]
        if isinstance(value, dict):
            nested = value.get("data") or value.get("contracts") or value.get("results")
            if isinstance(nested, list):
                return [row for row in nested if isinstance(row, dict)]
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    return []


def _extract_underlying_price(rows: Iterable[dict]) -> float | None:
    for row in rows:
        for key in ("underlying_price", "underlying_last", "underlying", "spot", "underlying_close", "stock_price"):
            value = row.get(key)
            if value not in (None, ""):
                try:
                    return float(value)
                except (TypeError, ValueError):
                    continue
    return None


def _load_alpha_vantage_underlying_close(symbol: str, as_of: date, api_key: str) -> float:
    query = urlencode(
        {
            "function": "TIME_SERIES_DAILY_ADJUSTED",
            "symbol": symbol.upper(),
            "outputsize": "full",
            "apikey": api_key,
        }
    )
    payload = _fetch_json(f"https://www.alphavantage.co/query?{query}")
    series = payload.get("Time Series (Daily)", {})
    if as_of.isoformat() not in series:
        raise ValueError(f"Could not find underlying close for {symbol} on {as_of}")
    return float(series[as_of.isoformat()]["4. close"])


def _contract_from_row(row: dict, underlying: str) -> OptionContract:
    option_type_raw = _first_present(row, "type", "option_type", "contract_type", "right", "side")
    option_type = "call" if str(option_type_raw).strip().lower() in {"call", "c"} else "put"
    strike = float(_first_present(row, "strike", "strike_price"))
    expiry = date.fromisoformat(str(_first_present(row, "expiration", "expiration_date", "expiry", "expirationDate"))[:10])
    bid = float(_first_present(row, "bid", "bid_price", default=0.0))
    ask = float(_first_present(row, "ask", "ask_price", default=0.0))
    last = float(_first_present(row, "last", "last_price", "mark", "close", default=0.0))
    implied_vol_raw = _first_present(row, "implied_volatility", "iv", "impliedVolatility", default=None)
    contract_symbol = str(_first_present(row, "contractID", "contract_id", "contractSymbol", "symbol", "option_symbol", default=""))
    return OptionContract(
        symbol=contract_symbol or f"{underlying}-{expiry.strftime('%Y%m%d')}-{option_type[0].upper()}{int(strike * 100):08d}",
        underlying=underlying,
        option_type=option_type,
        strike=strike,
        expiry=expiry,
        bid=bid,
        ask=ask,
        last=last,
        volume=int(float(_first_present(row, "volume", default=0))),
        open_interest=int(float(_first_present(row, "open_interest", "openInterest", default=0))),
        implied_vol=float(implied_vol_raw) if implied_vol_raw not in (None, "") else None,
    )


def _first_present(row: dict, *keys: str, default=None):
    for key in keys:
        if key in row and row[key] not in (None, ""):
            return row[key]
    return default
