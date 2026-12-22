# SPDX-License-Identifier: SUL-1.0
"""Checks what pandas 3 changed without raising an error.

The package must give the same answer with pandas 2 and pandas 3, so the
expected values here hold for both.
"""

import warnings

import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _frequencies

_DAYS = pd.date_range("2024-01-01", periods=4, unit="ns")


@pytest.mark.parametrize("freq", ["D", "24h", "1440min"])
def test_a_day_keeps_a_constant_length_however_it_is_written(freq):
    assert _frequencies.daily(freq)
    assert isinstance(_frequencies.rule(freq), _frequencies.FIXED)


@pytest.mark.parametrize("freq", ["2D", "h", "B", "W-SUN", "MS"])
def test_other_periods_are_not_a_day(freq):
    assert not _frequencies.daily(freq)


def test_calendar_columns_use_names_that_pandas_keeps():
    sales = pd.DataFrame({"ds": _DAYS, "y": 1.0})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = forecast.time_features(
            sales, features=("weekday", "dayofyear"), encoding="continuous"
        )
    assert result.frame["time_dayofyear"].is_monotonic_increasing
