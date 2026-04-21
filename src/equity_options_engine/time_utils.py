from __future__ import annotations

from datetime import date

from equity_options_engine.math_utils import year_fraction


def time_to_maturity(as_of: date, expiry: date) -> float:
    return year_fraction((expiry - as_of).days)
