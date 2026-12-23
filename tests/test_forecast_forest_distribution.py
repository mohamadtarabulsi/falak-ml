# SPDX-License-Identifier: SUL-1.0
"""Checks quantile regression forests against explicit training weights."""

import numpy as np
import pandas as pd
import pytest
from sklearn import base
from sklearn import ensemble

from falak_ml import forecast
from falak_ml.forecast.forest_distribution import (
    forest_quantiles,
    forest_samples,
)

_LAG = dict(lags=(1,), windows=(), ewm=(), calendar=False, scale=False)


def _data(values, horizon=1):
    dates = pd.date_range("2025-01-01", periods=len(values) + horizon)
    frame = pd.DataFrame({"unique_id": "a", "ds": dates})
    return frame.iloc[:-horizon].assign(y=values), frame.iloc[-horizon:]


def test_one_leaf_counts_each_training_label_once():
    """A bootstrap sample need not include the extrema of the distribution."""
    history, future = _data(np.arange(11.0), 2)
    tree = ensemble.RandomForestRegressor(
        n_estimators=3, min_samples_leaf=20, random_state=8
    )
    model = forest_quantiles((0.9, 0.1, 0.5), estimator=tree, **_LAG)
    rows = model(history, future.iloc[::-1], freq="D")
    np.testing.assert_array_equal(rows.ds, future.iloc[::-1].ds.repeat(3))
    np.testing.assert_array_equal(rows["quantile"], [0.1, 0.5, 0.9] * 2)
    np.testing.assert_array_equal(rows.prediction, [2, 6, 10, 1, 5, 9])
    assert not hasattr(tree, "estimators_")


@pytest.mark.parametrize("stacked", [False, True])
@pytest.mark.parametrize(
    "kind", [ensemble.RandomForestRegressor, ensemble.ExtraTreesRegressor]
)
def test_equal_mass_per_tree_matches_slow_reference(kind, stacked):
    """Computes each training row's mass directly from terminal node IDs."""
    values = np.random.default_rng(1).normal(size=50)
    history, future = _data(values, 3)
    template = kind(n_estimators=17, min_samples_leaf=3, random_state=11)
    levels = [0.031, 0.271, 0.509, 0.713, 0.959]
    model = forest_quantiles(
        levels,
        strategy="stacked" if stacked else "direct",
        estimator=template,
        **_LAG,
    )
    rows = model(history, future, freq="D")
    expected = []
    for lead in range(1, 4):
        if stacked:
            design = np.vstack(
                [
                    np.column_stack((values[:-h], np.full(len(values) - h, h)))
                    for h in range(1, 4)
                ]
            )
            labels = np.concatenate([values[h:] for h in range(1, 4)])
            query = [[values[-1], lead]]
        else:
            design = values[:-lead, None]
            labels = values[lead:]
            query = [[values[-1]]]
        fitted = base.clone(template).fit(design, labels)
        matches = fitted.apply(design) == fitted.apply(query)
        mass = (matches / matches.sum(axis=0)).mean(axis=1)
        order = np.argsort(labels)
        indices = np.searchsorted(mass[order].cumsum(), levels)
        expected.extend(labels[order[indices]])
    np.testing.assert_array_equal(rows.prediction, expected)


def test_path_mass_and_autoregression():
    """Each zero can go to one or two. Both outcomes lead back to zero."""
    history, future = _data([0, 1, 0, 2] * 10 + [0], 4)
    template = ensemble.ExtraTreesRegressor(
        n_estimators=3, random_state=17, bootstrap=False
    )
    model = forest_samples(estimator=template, samples=4096, **_LAG)
    rows = model(history, future, freq="D")
    pd.testing.assert_frame_equal(rows, model(history, future, freq="D"))
    draws = rows.pivot(index="sample", columns="ds", values="prediction")
    np.testing.assert_array_equal(draws.values[:, 1::2], 0)
    odd = draws.values[:, ::2]
    assert set(np.unique(odd)) == {1, 2}
    np.testing.assert_allclose(odd.mean(axis=0), 1.5, atol=0.04)
    other = forest_samples(estimator=template, samples=4096, seed=1, **_LAG)
    assert not rows.equals(other(history, future, freq="D"))


@pytest.mark.parametrize("strategy", ["direct", "stacked", "recursive"])
def test_delayed_forecasts_hide_unreleased_targets_and_inputs(strategy):
    dates = pd.date_range("2024-02-10", periods=35)
    left = pd.DataFrame(
        {
            "unique_id": "a",
            "ds": dates,
            "y": dates.day * 3.0,
            "traffic": dates.day_of_week * 2.0,
            "type": "city",
            "stores": 10,
            "promo": (dates.day_of_week == 2).astype(int),
            "known_at": dates - pd.Timedelta(7, "D"),
            "available_at": dates + pd.Timedelta(2, "D"),
        }
    )
    right = left.assign(unique_id="ab", type="town", stores=3, y=left.y / 3)
    data = pd.concat([left, right]).sample(frac=1, random_state=5)
    estimator = ensemble.RandomForestRegressor(n_estimators=7, random_state=1)
    if strategy == "recursive":
        model = forest_samples(estimator=estimator, samples=4)
        label = "sample"
    else:
        model = forest_quantiles(estimator=estimator, strategy=strategy)
        label = "quantile"
    options = dict(
        models={"forest": model},
        horizon=(1, 3),
        windows=1,
        known=("promo",),
        past=("traffic",),
        categorical=("type",),
        static=("stores",),
    )
    original = forecast.probabilistic(data, **options)
    assert set(original.horizon) == {1, 3}
    assert len(original) == 4 * original[label].nunique()
    hidden = data.available_at >= original.origin.min()
    data.loc[hidden, ["y", "stores", "traffic"]] = 999999
    data.loc[hidden, "type"] = "unknown"
    altered = forecast.probabilistic(data, **options)
    pd.testing.assert_series_equal(original.prediction, altered.prediction)


def test_release_filter_removes_ineligible_leaf_labels():
    """An unavailable training feature excludes its response even at a leaf."""
    history, future = _data([1, 2, 3, 400, 5])
    history["promo"] = 0
    future = future.assign(promo=0)
    stamps = history.ds - pd.Timedelta(3, "D")
    stamps.iloc[3] = history.ds.iloc[3]
    history.attrs["forecast_known_at"] = stamps
    model = forest_quantiles((0.99,), **_LAG)
    assert model(history, future, freq="D").prediction.item() == 5


def test_small_history_and_constant_series():
    history, future = _data([8] * 9, 3)
    with pytest.raises(ValueError, match="at least 10"):
        forest_quantiles()(history, future, freq="D")
    rows = forest_samples(samples=2)(history, future, freq="D")
    np.testing.assert_array_equal(rows.prediction, 8)


@pytest.mark.parametrize(
    "factory,options,message",
    [
        (forest_quantiles, {"quantiles": None}, "Expected quantiles"),
        (forest_quantiles, {"quantiles": (0.5, 0.5)}, "distinct"),
        (forest_quantiles, {"strategy": "recursive"}, "direct or stacked"),
        (forest_samples, {"samples": 1}, "at least two"),
        (forest_samples, {"seed": -10}, "seed"),
        (forest_samples, {"seed": True}, "seed"),
    ],
)
def test_invalid_configuration(factory, options, message):
    with pytest.raises(ValueError, match=message):
        factory(**options)


def test_other_estimators_unsupported():
    with pytest.raises(TypeError, match="RandomForestRegressor"):
        forest_quantiles(estimator=ensemble.GradientBoostingRegressor())


def test_exact_cdf_boundary_with_many_tiny_contributions():
    history, future = _data(np.arange(1001.0))
    forest = ensemble.RandomForestRegressor(
        n_estimators=64, min_samples_leaf=2000, random_state=0
    )
    levels = (0.5, np.nextafter(0.5, 1.0), 0.9, np.nextafter(1.0, 0.0))
    rows = forest_quantiles(levels, estimator=forest, **_LAG)(
        history, future, freq="D"
    )
    np.testing.assert_array_equal(rows.prediction, [500, 501, 900, 1000])
