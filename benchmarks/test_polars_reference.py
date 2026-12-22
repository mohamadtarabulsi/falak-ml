# SPDX-License-Identifier: SUL-1.0
"""Compare recursive rolling forecasts with MLForecast on a Polars input."""

import pathlib
import warnings

import numpy as np
import pytest
from sklearn.linear_model import Ridge

from falak_ml.forecast import polars_cv


def test_recursive_against_mlforecast():
    """Match recursive callbacks over four overlapping forecast windows."""
    pl = pytest.importorskip("polars")
    upstream = pytest.importorskip("mlforecast")
    path = (
        pathlib.Path(__file__).resolve().parents[1] / "examples" / "daily.csv"
    )
    data = pl.read_csv(path, try_parse_dates=True)
    engine = upstream.MLForecast(
        models={"ridge": Ridge()}, freq="1d", lags=[1, 7], num_threads=1
    )

    def before(rows):
        return rows.with_columns(pl.col("lag1") + 0.5)

    # utilsforecast 0.2 uses the previous Polars explode and concat defaults.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            r"In Polars 2\.0, the default behavior for `empty_as_null`",
            category=DeprecationWarning,
            module=r"utilsforecast\.processing",
        )
        warnings.filterwarnings(
            "ignore",
            "the default behavior of `how='horizontal'` for `concat`",
            category=DeprecationWarning,
            module=r"utilsforecast\.processing",
        )
        full = engine.cross_validation(
            data,
            n_windows=4,
            h=4,
            step_size=2,
            before_predict_callback=before,
            after_predict_callback=lambda values: values + 0.1,
        )
    expected = full.filter(
        pl.col("ds") > pl.col("cutoff") + pl.duration(days=1)
    ).sort("cutoff", "unique_id", "ds")
    actual = polars_cv(
        data,
        strategy="recursive",
        windows=4,
        horizon=3,
        gap=1,
        step=2,
        before_predict=before,
        after_predict=lambda rows: rows.with_columns(
            pl.col("prediction") + 0.1
        ),
    )
    assert actual["unique_id"].equals(expected["unique_id"])
    assert actual["ds"].cast(pl.Date).equals(expected["ds"])
    assert (
        actual["origin"]
        .cast(pl.Date)
        .equals(
            expected.select(pl.col("cutoff") + pl.duration(days=1)).to_series()
        )
    )
    np.testing.assert_allclose(
        actual["prediction"], expected["ridge"], rtol=1e-7, atol=1e-8
    )
