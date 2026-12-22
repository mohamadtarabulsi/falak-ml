# SPDX-License-Identifier: SUL-1.0
"""Regression coverage for historical issue times with delayed releases."""

import numpy as np
import pandas as pd
import pytest
from sklearn import dummy

from falak_ml.forecast.regression import regression
from falak_ml.forecast.staggered import (
    backtest_staggered,
    predict_staggered,
)


def _recipe(strategy):
    """Returns the mean target among rows that passed the release checks."""
    return regression(
        dummy.DummyRegressor(),
        lags=(1,),
        windows=(),
        ewm=(),
        calendar=False,
        scale=False,
        strategy=strategy,
    )


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
@pytest.mark.parametrize("freq", ["D", "MS"])
def test_constant_reporting_delay(strategy, freq):
    """A release at the next timestamp becomes usable one period later."""
    dates = pd.date_range("2025-01-01", periods=13, freq=freq)
    data = pd.DataFrame(
        {"ds": dates[:-1], "available_at": dates[1:], "y": range(12)}
    )
    model = _recipe(strategy)
    result = backtest_staggered(data, model, windows=2, freq=freq)
    assert result.bridge.tolist() == [1, 1]
    assert result.train_end.tolist() == [dates[8], dates[9]]
    first = 1 if strategy == "recursive" else 2
    np.testing.assert_allclose(
        result.prediction, [np.mean(range(first, n)) for n in (9, 10)]
    )
    data.loc[9:, "y"] = 99_999
    changed = backtest_staggered(data, model, windows=2, freq=freq)
    assert changed.prediction.iloc[0] == result.prediction.iloc[0]


def test_strict_target_feature_release_per_delay_group():
    """One group can use a donor at lead two while a second cannot."""
    dates = pd.date_range("2025-01-01", periods=9)
    rows = pd.DataFrame(
        {
            "ds": dates[:-1],
            "price": 1.0,
            "known_at": dates[:-1] - pd.Timedelta(hours=1),
            "y": range(8),
        }
    )
    # A late price at the target timestamp must miss the issue cutoff.
    rows.loc[4, "known_at"] = dates[4]
    data = pd.concat(
        [
            rows.assign(unique_id="late", available_at=dates[1:]),
            rows.assign(unique_id="now", available_at=dates[:-1]),
        ],
        ignore_index=True,
    )
    future = pd.DataFrame(
        {
            "unique_id": ["late", "now"],
            "ds": dates[-1],
            "price": 2.0,
            "known_at": dates[-2],
        }
    )
    result = predict_staggered(
        data, _recipe("direct"), known=["price"], future=future
    )
    assert result.bridge.tolist() == [1, 0]
    # A lag published on the following date qualifies only for the
    # delayed group. Both groups must discard the late price at index 4.
    np.testing.assert_allclose(
        result.prediction,
        [np.mean([2, 3, 5, 6, 2, 3, 5, 6, 7]), np.mean([1, 2, 3, 5, 6, 7])],
    )
