# SPDX-License-Identifier: SUL-1.0
"""Tests how a panel reads numbers and explains the cells it refuses."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _table(count=40):
    """Returns one daily series with a planned input."""
    day = np.arange(count)
    return pd.DataFrame(
        {
            "ds": pd.date_range("2025-01-01", periods=count),
            "y": 10.0 + day % 7 + 3 * (day % 5 == 0),
            "promo": (day % 5 == 0).astype(float),
            "known_at": "2024-12-01",
        }
    )


def _backtest(table):
    models = {"m": forecast.regression(lags=(1, 7), windows=())}
    return forecast.backtest(
        table, models, horizon=3, windows=2, known=("promo",)
    )


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("y", "1,002", "not '1,002'. forecast.clean_data reads"),
        ("y", True, "y requires finite numeric values, not True"),
        ("y", np.inf, "not inf"),
        ("promo", "sale", "promo requires finite numeric values, not 'sale'"),
        ("promo", None, "but 1 of 40 rows are blank. Fill them in, or see"),
        ("promo", np.nan, "but 1 of 40 rows are blank"),
    ],
)
def test_errors_show_the_cell(field, value, message):
    """Name the first wrong cell, or count the blank ones."""
    table = _table()
    if not isinstance(value, float):
        table = table.astype({field: object})
    table.loc[20, field] = value
    with pytest.raises(ValueError, match=message) as found:
        _backtest(table)
    # Only text in y can be repaired by the function the message names.
    assert ("clean_data" in str(found.value)) == (value == "1,002")
