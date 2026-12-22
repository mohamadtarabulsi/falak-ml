# SPDX-License-Identifier: SUL-1.0
"""Checks the forecast that the package test makes from daily.csv.

Usage: python check_forecast.py HISTORY FORECAST VERSION
"""

import importlib.metadata
import sys

import pandas as pd


def check(past: pd.DataFrame, rows: pd.DataFrame) -> None:
    """Checks the next seven days of one series against its last seven.

    Args:
        past: The observed rows with ds and y, oldest first.
        rows: The forecast rows of the same series.

    Raises:
        ValueError: If dates are missing or the values are implausible.
    """
    week = pd.date_range(past["ds"].iloc[-1], periods=8)[1:]
    if list(rows["ds"]) != list(week):
        raise ValueError(f"Expected the dates {week}:\n{rows}")
    # The example repeats each week with little noise and a small trend.
    change = rows["forecast"].to_numpy() / past["y"].to_numpy()[-7:] - 1
    if not (abs(change) < 0.2).all():
        raise ValueError(f"Forecast is far from the last week:\n{rows}")
    if not rows["forecast"].between(rows["low"], rows["high"]).all():
        raise ValueError(f"Forecast is outside its own range:\n{rows}")


def main() -> None:
    """Checks the installed version, then every series of the forecast."""
    history, forecast, version = sys.argv[1:]
    installed = importlib.metadata.version("falak-ml")
    if installed != version:
        raise ValueError(f"Recipe says {version}, package says {installed}")
    past = dict(
        list(pd.read_csv(history, parse_dates=["ds"]).groupby("unique_id"))
    )
    rows = dict(
        list(pd.read_csv(forecast, parse_dates=["ds"]).groupby("unique_id"))
    )
    if past.keys() != rows.keys():
        raise ValueError(f"Expected {list(past)}, found {list(rows)}")
    for name, observed in past.items():
        check(observed, rows[name])
    print("The forecast is plausible.")


if __name__ == "__main__":
    main()
