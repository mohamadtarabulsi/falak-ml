# SPDX-License-Identifier: SUL-1.0
"""Numerical stability of recursive features on nearly constant windows."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml import forecast


@pytest.mark.parametrize("size", [45, 500, 2000])
def test_straight_line_continuation(size: int) -> None:
    """A constant rolling spread must not amplify recursive rounding errors."""
    table = pd.DataFrame(
        {"ds": pd.date_range("2024-02-01", periods=size), "y": range(size)}
    )
    model = forecast.regression(
        pipeline.make_pipeline(
            preprocessing.StandardScaler(), linear_model.Ridge(alpha=0.01033)
        ),
        lags=(1, 2),
    )
    future = forecast.predict(table, {"ridge": model}, horizon=4)
    np.testing.assert_allclose(
        future.prediction, np.arange(size, size + 4), atol=0.2
    )
