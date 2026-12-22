# SPDX-License-Identifier: SUL-1.0
"""Audits training rows and in-sample predictions against literal examples."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model
from sklearn.frozen import FrozenEstimator

from falak_ml import forecast
from falak_ml.forecast.fitted import preprocess_regression


def _panel():
    """Returns unsorted records with three IDs and two history lengths."""
    parts = []
    for index, count in enumerate([11, 8, 11]):
        dates = pd.date_range(end="2024-01-11", periods=count, unit="ns")
        parts.append(
            pd.DataFrame(
                {
                    "unique_id": str(index),
                    "ds": dates,
                    "y": np.arange(count, dtype=float) ** 2 + index,
                    "region": "east" if index else "west",
                    "size": index,
                    "price": np.arange(count) / 2,
                    "traffic": np.arange(count) * 5,
                    "known_at": dates.shift(-4),
                    "available_at": dates,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


@pytest.mark.parametrize("strategy", ["direct", "stacked"])
def test_release_masks_match_manual_windows(strategy):
    data = _panel()
    data.loc[4, "available_at"] = data.loc[5, "ds"]
    data.loc[16, "known_at"] = data.loc[16, "ds"]
    prepared = preprocess_regression(
        data.iloc[::-1],
        forecast.regression(
            lags=(1,),
            windows=(),
            ewm=(),
            calendar=False,
            scale=False,
            strategy=strategy,
        ),
        horizon=[1, 3],
        static=["size"],
        categorical=["region"],
        past=["traffic"],
        known=["price"],
    )
    table = prepared.to_frame()
    expected = []
    for uid, series in data.groupby("unique_id"):
        for lead in [1, 3]:
            for idx in range(lead, len(series)):
                target = series.iloc[idx]
                origin = series.iloc[idx - lead + 1]["ds"]
                history = series.iloc[: idx - lead + 1]
                if (
                    target["known_at"] >= origin
                    or history.available_at.max() >= origin
                ):
                    continue
                expected.append(
                    [
                        uid,
                        target["ds"],
                        origin,
                        lead,
                        target["y"],
                        target["y"],
                        history.y.iloc[-1],
                        history.traffic.iloc[-1],
                        target["size"],
                        target["region"] == "east",
                        target["region"] == "west",
                        target["price"],
                    ]
                )
    names = [
        "lag1",
        "past_traffic",
        "static_size",
        "category_region=east",
        "category_region=west",
        "known_price",
    ]
    columns = [
        "unique_id",
        "ds",
        "origin",
        "horizon",
        "actual",
        "target",
        *names,
    ]
    truth = pd.DataFrame(expected, columns=columns)
    if strategy == "stacked":
        truth["lead"] = truth["horizon"]
        names.append("lead")
    assert list(prepared.feature_names) == names
    truth[names] = truth[names].astype(float)
    keys = ["unique_id", "ds", "origin"]
    pd.testing.assert_frame_equal(
        table.sort_values(keys).reset_index(drop=True),
        truth.sort_values(keys).reset_index(drop=True),
    )
    fit = prepared.fit(linear_model.Ridge(), fitted=True)
    assert fit.feature_names == prepared.feature_names
    assert sum(fit.training_rows) == len(table)
    fitted = fit.fitted_values()
    pd.testing.assert_frame_equal(fitted.iloc[:, :5], table.iloc[:, :5])
    groups = (
        table.groupby("horizon") if strategy == "direct" else [(None, table)]
    )
    for _, group in groups:
        estimator = linear_model.Ridge().fit(group[names], group.target)
        np.testing.assert_allclose(
            fitted.loc[group.index, "prediction"],
            estimator.predict(group[names]),
        )


@pytest.mark.parametrize("lag_model", [False, True])
def test_per_series_rescaling_and_reuse(lag_model):
    data = _panel()[["unique_id", "ds", "y"]]
    model = (
        forecast.lag_regression(
            lags=(1, 2), rolling=(3,), expanding=True, scale=True
        )
        if lag_model
        else forecast.regression(
            lags=(1, 2),
            windows=(3,),
            transforms={2: lambda x: x.mean(axis=1)},
            ewm=(0.5,),
        )
    )
    prepared = preprocess_regression(data, model, horizon=3)
    table = prepared.to_frame()
    original = table.copy()
    first = prepared.fit(
        linear_model.LinearRegression(copy_X=False), fitted=True
    )
    keys = list(first.feature_names)
    assert len(keys) == len(set(keys))
    expected = linear_model.LinearRegression().fit(table[keys], table.target)
    predicted = expected.predict(table[keys])
    for uid, series in data.groupby("unique_id"):
        mask = table.unique_id == uid
        actual = series.y.to_numpy()
        np.testing.assert_allclose(
            table.loc[mask, "target"],
            (table.loc[mask, "actual"] - actual.mean()) / actual.std(),
        )
        predicted[mask] = predicted[mask] * actual.std() + actual.mean()
    np.testing.assert_allclose(
        first.fitted_values().prediction, predicted, atol=1e-9
    )
    assert set(first.fitted_values().horizon) == {1}
    table.loc[0, "target"] = 123.0
    pd.testing.assert_frame_equal(prepared.to_frame(), original)
    second = prepared.fit()
    pd.testing.assert_frame_equal(
        second.predict(),
        forecast.fit_regression(data, model, horizon=3).predict(),
    )


def test_fitted_snapshots_are_private_and_excluded_from_storage(tmp_path):
    data = _panel()[["unique_id", "ds", "y"]]
    fit = forecast.fit_regression(data, fitted=True)
    original = fit.fitted_values()
    modified = fit.fitted_values()
    modified.loc[0, "actual"] = -999
    fit.update(fit.make_future_dataframe().assign(y=10.0))
    pd.testing.assert_frame_equal(fit.fitted_values(), original)
    assert set(fit.subset(["0"]).fitted_values().unique_id) == {"0"}
    path = tmp_path / "test.falak"
    forecast.save_regression(fit, path)
    loaded = forecast.load_regression(path)
    with pytest.raises(ValueError, match="fitted=True"):
        loaded.fitted_values()
    new = data.loc[data.unique_id == "0"].assign(unique_id="new")
    new["ds"] = pd.date_range(end="2024-01-12", periods=len(new))
    with pytest.raises(ValueError, match="fitted=True"):
        fit.transfer(new).fitted_values()


def test_invalid_fit_options():
    prepared = preprocess_regression(_panel()[["unique_id", "ds", "y"]])
    with pytest.raises(TypeError, match="fitted"):
        prepared.fit(fitted="yes")
    with pytest.raises(ValueError, match="regressor"):
        prepared.fit("ridge")


def test_partial_fit_learns_from_the_new_rows_only():
    """Compares two batches with a plain loop over both series."""
    data = _panel().query("unique_id != '1'")[["unique_id", "ds", "y"]]
    data["y"] /= 100
    recipe = forecast.regression(
        lags=(1, 3), windows=(), ewm=(), calendar=False, scale=False
    )
    options = {"learning_rate": "constant", "eta0": 0.1, "random_state": 0}
    learner = linear_model.SGDRegressor(**options)
    plain = linear_model.SGDRegressor(**options)
    last = pd.Timestamp("2024-01-01")
    paths = [part["y"].to_numpy() for _, part in data.groupby("unique_id")]
    for start, stop in ((3, 8), (8, 11)):
        end = pd.Timestamp("2024-01-01") + pd.Timedelta(stop - 1, "D")
        prepared = preprocess_regression(data[data["ds"] <= end], recipe)
        ((_, inputs, target, _),) = prepared.iter_xy(as_numpy=True)
        new = (prepared.to_frame()["ds"] > last).to_numpy()
        learner.partial_fit(inputs[new], target[new])
        last = end
        rows = [
            (y[i - 1], y[i - 3], y[i])
            for y in paths
            for i in range(start, stop)
        ]
        plain.partial_fit([row[:2] for row in rows], [row[2] for row in rows])
    np.testing.assert_allclose(learner.coef_, plain.coef_, rtol=1e-12)
    result = prepared.fit(FrozenEstimator(learner)).predict()
    expected = plain.predict([(y[-1], y[-3]) for y in paths])
    np.testing.assert_allclose(result["prediction"], expected, rtol=1e-12)
