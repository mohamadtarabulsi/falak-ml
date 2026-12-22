# SPDX-License-Identifier: SUL-1.0
"""Exercise pooled Polars lag features on interleaved series."""

import numpy as np
import pandas as pd
import pytest
from sklearn import base

from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast.lag_group import grouped_lag_features
from falak_ml.forecast.polars_run import fit_polars, polars_run

pl = pytest.importorskip("polars")
_REQUEST = {1: [lt.Lag(1)]}


class _First(base.BaseEstimator):
    """Echo the first predictor and save the training rows."""

    def fit(self, x, y):
        del y
        self.rows_ = x
        return self

    def predict(self, x):
        return x[:, 0]


def _data(size):
    return pl.DataFrame(
        [
            {"unique_id": uid, "ds": i, "y": i + k, "store": store}
            for i in range(size)
            for k, (uid, store) in enumerate(
                [("c", "west"), ("a", "east"), ("b", "east")]
            )
        ]
    )


@pytest.mark.parametrize("stat", ["sum", "mean", "min", "max", "count"])
@pytest.mark.parametrize("keys", [(), ("store",)])
def test_group_aggregation(stat, keys):
    """Check rows and feature names against the pandas implementation."""
    data = _data(20)
    requests = {2: [lt.Lag(2), lt.SeasonalRollingMean(2, 3), lt.ExpandingMax()]}
    fitted = fit_polars(
        data,
        {"capture": _First()},
        horizon=2,
        freq=1,
        lags=(),
        groupby=keys,
        group_lag_transforms=requests,
        time_agg=stat,
    )
    sales = pd.DataFrame(data.to_dicts())
    sales["ds"] = pd.to_datetime(sales["ds"], unit="D")
    expected = grouped_lag_features(
        sales, groupby=keys, time_agg=stat, lag_transforms=requests
    )
    training = expected[expected["ds"] <= sales["ds"].max()].dropna()
    assert fitted.feature_names == tuple(training.columns[2:])
    np.testing.assert_allclose(
        fitted.estimators["capture"][1].rows_, training.iloc[:, 2:]
    )


def _options():
    return dict(
        models={"first": _First()},
        horizon=2,
        freq=1,
        lags=(),
        groupby=["store"],
        group_lag_transforms=_REQUEST,
    )


def test_recursive_groups():
    """Group total feeds back twice for east and once for west."""
    sales = _data(8)
    run = polars_run(sales, windows=2, strategy="recursive", **_options())
    assert run.future["prediction"].to_list() == [17, 34, 17, 34, 7, 7]
    state = run.fitted.checkpoint()
    assert state["store"].to_list() == ["east", "east", "west"]
    new = _data(9).filter(pl.col("ds") == 8)
    updated = run.fitted.update(new)
    assert updated.predict()["prediction"].to_list() == [19, 38, 19, 38, 8, 8]
    assert updated.resume(state).predict().equals(run.future)


def test_staggered_groups():
    """Aggregate only members observed at each step."""
    sales = _data(8).filter((pl.col("unique_id") != "b") | (pl.col("ds") > 3))
    fitted = fit_polars(sales, **_options())
    rows = fitted.estimators["first"][1].rows_
    np.testing.assert_allclose(rows[:7, 0], [1, 2, 3, 4, 11, 13, 15])


def test_delayed_member():
    """A late report blocks the whole group, leaving other groups available."""
    late = (pl.col("unique_id") == "a") & (pl.col("ds") == 4)
    sales = _data(8).with_columns(
        available_at=pl.when(late).then(6).otherwise(pl.col("ds"))
    )
    fitted = fit_polars(sales, **_options())
    rows = fitted.estimators["first"][1].rows_
    assert rows.shape == (19, 1)
    np.testing.assert_allclose(rows[-7:, 0], range(7))
    assert 11 not in rows[:, 0]
    with pytest.raises(ValueError, match="Unreleased"):
        fit_polars(sales.filter(pl.col("ds") <= 4), **_options())


def test_group_membership():
    """Refuse relabelling, including at resume or update."""
    sales = _data(8)
    fitted = fit_polars(sales, **_options())
    checkpoint = fitted.checkpoint().with_columns(store=pl.lit("north"))
    with pytest.raises(ValueError, match="Group membership"):
        fitted.resume(checkpoint)
    with pytest.raises(ValueError, match="Group membership"):
        fitted.update(
            checkpoint.with_columns(ds=pl.lit(8), available_at=pl.lit(8))
        )
    with pytest.raises(ValueError, match="Group labels"):
        fit_polars(sales.with_columns(store=pl.lit(" ")), **_options())
    with pytest.raises(ValueError, match="Group labels"):
        fit_polars(sales.with_columns(store=pl.lit(0.5)), **_options())


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("groupby", "store"),
        ("groupby", [1]),
        ("groupby", ["y"]),
        ("time_agg", "other"),
        ("group_lag_transforms", None),
    ],
)
def test_invalid_groups(key, value):
    """Reject invalid or unused group settings before fitting."""
    options = _options()
    options[key] = value
    with pytest.raises(ValueError):
        fit_polars(_data(8), **options)
