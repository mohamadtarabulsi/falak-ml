# SPDX-License-Identifier: SUL-1.0
"""Checks what pandas 3 changed without raising an error.

The package must give the same answer with pandas 2 and pandas 3, so the
expected values here hold for both.
"""

import warnings

import pandas as pd

from falak_ml import forecast

_DAYS = pd.date_range("2024-01-01", periods=4, unit="ns")


def test_calendar_columns_use_names_that_pandas_keeps():
    sales = pd.DataFrame({"ds": _DAYS, "y": 1.0})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = forecast.time_features(
            sales, features=("weekday", "dayofyear"), encoding="continuous"
        )
    assert result.frame["time_dayofyear"].is_monotonic_increasing
