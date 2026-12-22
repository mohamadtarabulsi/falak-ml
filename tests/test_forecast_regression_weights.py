# SPDX-License-Identifier: SUL-1.0
"""Checks target-date alignment and weighted regression against manual fits."""

import numpy as np
import pandas as pd
import pytest
from sklearn import config_context, dummy, linear_model, neighbors, pipeline
from sklearn import preprocessing

from falak_ml import forecast


def _panel():
    """Builds unequal histories with a delayed feature and target."""
    parts = []
    for index, count in enumerate([12, 8, 12]):
        dates = pd.date_range(end="2024-01-12", periods=count)
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": str(index),
                    "ds": dates,
                    "y": np.arange(count, dtype=float) ** 2 + index,
                    "cost": np.arange(count, dtype=float) + 3 * index,
                    "price": np.arange(count) / 3,
                    "known_at": dates.shift(-4),
                    "available_at": dates,
                }
            )
        )
    data = pd.concat(parts, ignore_index=True)
    data.loc[4, "available_at"] = data.loc[5, "ds"]
    data.loc[16, "known_at"] = data.loc[16, "ds"]
    return data


def _model(strategy="recursive", estimator=None):
    return forecast.regression(
        estimator,
        lags=(1,),
        windows=(),
        ewm=(),
        calendar=False,
        scale=False,
        strategy=strategy,
    )


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
def test_weighted_pipeline_matches_manual_fit(strategy):
    data = _panel()
    prepared = forecast.preprocess_regression(
        data.iloc[::-1],
        _model(strategy),
        horizon=3,
        known=["price"],
        sample_weight="cost",
    )
    table = prepared.to_frame()
    assert "sample_weight" not in prepared.feature_names
    expected = table.merge(data[["unique_id", "ds", "cost"]], sort=False)
    np.testing.assert_array_equal(table.sample_weight, expected.cost)
    with config_context(enable_metadata_routing=True):
        fitted = prepared.fit(fitted=True)
    observed = fitted.fitted_values()
    parts = (
        table.groupby("horizon") if strategy == "direct" else [(None, table)]
    )
    predictions = []
    for _, part in parts:
        matrix = part[list(prepared.feature_names)].to_numpy()
        scale = preprocessing.StandardScaler().fit(
            matrix, sample_weight=part.sample_weight
        )
        design = scale.transform(matrix)
        model = linear_model.Ridge().fit(
            design, part.target, sample_weight=part.sample_weight
        )
        predictions.extend(model.predict(design))
    np.testing.assert_allclose(observed.prediction, predictions)
    assert not observed.duplicated(["unique_id", "ds", "horizon"]).any()
    pd.testing.assert_frame_equal(prepared.to_frame(), table)


def test_differences_and_nested_pipeline_honor_target_date_weights():
    series = _panel().iloc[:12][["ds", "y", "cost"]].copy()
    series.loc[2:7, "cost"] = 0.0
    model = pipeline.make_pipeline(
        preprocessing.PolynomialFeatures(),
        pipeline.make_pipeline("passthrough", dummy.DummyRegressor()),
    )
    fitted = forecast.fit_regression(
        series,
        forecast.transform(_model(estimator=model), differences=1),
        horizon=3,
        sample_weight="cost",
    )
    # One difference and one lag leave the third target onward.
    delta = np.average(series.y.diff().iloc[2:], weights=series.cost.iloc[2:])
    expected = series.y.iloc[-1] + delta * np.arange(1, 4)
    np.testing.assert_allclose(fitted.predict().prediction, expected)
    new = pd.DataFrame({"ds": ["2024-01-13"], "y": [300.0]})
    fitted.update(new)
    np.testing.assert_allclose(fitted.predict(1).prediction, 300.0 + delta)


@pytest.mark.parametrize("strategy", ["direct", "stacked"])
def test_positive_weight_required_after_filters_per_lead(strategy):
    data = _panel().iloc[:12].copy()
    data["cost"] = 0.0
    data.loc[1, "cost"] = 1.0
    with pytest.raises(ValueError, match="sample_weight for lead 3"):
        forecast.fit_regression(
            data, _model(strategy), horizon=[1, 3], sample_weight="cost"
        )
    data.loc[3, "cost"] = 1.0
    data.loc[3, "known_at"] = data.loc[3, "ds"]
    with pytest.raises(ValueError, match="sample_weight for lead 3"):
        forecast.fit_regression(
            data,
            _model(strategy),
            horizon=[1, 3],
            known=["price"],
            sample_weight="cost",
        )


def test_unsupported_learner_and_ambiguous_weight_columns():
    data = _panel()
    prepared = forecast.preprocess_regression(
        data, _model(), sample_weight="cost"
    )
    with pytest.raises(ValueError, match="accept sample_weight"):
        prepared.fit(neighbors.KNeighborsRegressor())
    with pytest.raises(ValueError, match="separate weight column"):
        forecast.fit_regression(
            data, _model(), sample_weight="price", known=["price"]
        )
    data["region"] = "south"
    with pytest.raises(ValueError, match="separate weight column"):
        forecast.fit_regression(
            data, _model(), sample_weight="region", categorical=["region"]
        )


@pytest.mark.parametrize("value", [-1.0, np.inf, np.nan])
def test_invalid_weights_fail_before_fitting(value):
    data = _panel()
    data.loc[2, "cost"] = value
    with pytest.raises(ValueError, match="nonnegative|finite numeric"):
        forecast.fit_regression(data, _model(), sample_weight="cost")


def test_constant_columns_keep_exact_weighted_moments():
    data = _panel().iloc[:12].copy()
    data["cost"] = np.linspace(0.0, 1.0, len(data))
    data.loc[1, "cost"] = 0.0
    data["price"] = 0.1
    data.loc[1, "price"] = 1000.0
    prepared = forecast.preprocess_regression(
        data, _model(), known=["price"], sample_weight="cost"
    )
    table = prepared.to_frame()
    fitted = prepared.fit(fitted=True)
    scaler = fitted._estimators[0][0]  # pylint: disable=protected-access
    position = prepared.feature_names.index("known_price")
    assert scaler.mean_[position] == 0.1
    assert scaler.var_[position] == 0.0
    assert scaler.scale_[position] == 1.0
    pd.testing.assert_frame_equal(table, prepared.to_frame())
