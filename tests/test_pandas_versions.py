# SPDX-License-Identifier: SUL-1.0
"""Checks what pandas 3 changed without raising an error.

The package must give the same answer with pandas 2 and pandas 3, so the
expected values here hold for both.
"""

import warnings

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _frequencies
from falak_ml.forecast import _messy_text
from falak_ml.forecast import _ragged

_DAYS = pd.date_range("2024-01-01", periods=4, unit="ns")


@pytest.mark.parametrize("freq", ["D", "24h", "1440min"])
def test_a_day_keeps_a_constant_length_however_it_is_written(freq):
    assert _frequencies.daily(freq)
    assert isinstance(_frequencies.rule(freq), _frequencies.FIXED)


@pytest.mark.parametrize("freq", ["2D", "h", "B", "W-SUN", "MS"])
def test_other_periods_are_not_a_day(freq):
    assert not _frequencies.daily(freq)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("H", "h"),
        ("15T", "15min"),
        ("1D12H", "36h"),
        ("M", "ME"),
        ("Q-MAR", "QE-MAR"),
        ("AS-JUL", "YS-JUL"),
    ],
)
def test_a_model_saved_with_an_old_frequency_name_still_opens(old, new):
    with pytest.warns(FutureWarning, match="pandas 3 reads"):
        offset = _frequencies.rule(old)
    assert offset == pd.tseries.frequencies.to_offset(new)


@pytest.mark.parametrize("freq", ["D", "W-MON", "QS-APR", "2h", "-1h"])
def test_current_frequency_names_give_no_warning(freq):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        offset = _frequencies.rule(freq)
    assert offset == pd.tseries.frequencies.to_offset(freq)


def test_calendar_columns_use_names_that_pandas_keeps():
    sales = pd.DataFrame({"ds": _DAYS, "y": 1.0})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = forecast.time_features(
            sales, features=("weekday", "dayofyear"), encoding="continuous"
        )
    assert result.frame["time_dayofyear"].is_monotonic_increasing


def test_an_unknown_label_gets_no_code_and_no_warning():
    labels = pd.Series(["south", "north", "east"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        codes = _ragged.coded(labels, ["north", "south"])
    assert codes.tolist() == [1, 0, -1]
    assert codes.dtype == np.int8


def test_dates_get_one_type_wherever_they_come_from():
    pytest.importorskip("pyarrow")
    days = pd.Series(_DAYS)
    for kind in ("datetime64[s]", "datetime64[us]", "timestamp[us][pyarrow]"):
        dates, note = _messy_text.dates(days.astype(kind))
        assert (dates.dtype, note) == (days.dtype, None)
        assert dates.equals(days)
