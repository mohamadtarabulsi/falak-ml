# SPDX-License-Identifier: SUL-1.0
"""Checks weighted distributions against explicit probability calculations."""

import numpy as np
import pandas as pd
import pytest
from sklearn import base
from sklearn import ensemble

from falak_ml import forecast

_LAG = dict(lags=(1,), windows=(), ewm=(), calendar=False, scale=False)


def _data(values, weights):
    return pd.DataFrame(
        {
            "unique_id": "a",
            "ds": pd.date_range("2025-01-01", periods=len(values)),
            "y": values,
            "weight": weights,
        }
    )


def _fit(data, recipe, levels):
    return forecast.Predictor(2, sample_weight="weight").fit_quantiles(
        data,
        {"forest": recipe},
        quantiles=levels,
        windows=2,
        ensemble=False,
    )


@pytest.mark.parametrize("stacked", [False, True])
@pytest.mark.parametrize(
    "kind", [ensemble.RandomForestRegressor, ensemble.ExtraTreesRegressor]
)
def test_probability_mass(kind, stacked):
    """Each tree votes equally. Target weights determine votes within leaves."""
    values = np.random.default_rng(1).normal(size=50)
    weights = (np.arange(len(values)) % 7) ** 2
    template = kind(n_estimators=17, min_samples_leaf=3, random_state=11)
    levels = [0.031, 0.271, 0.509, 0.713, 0.959]
    recipe = forecast.forest_quantiles(
        levels,
        strategy="stacked" if stacked else "direct",
        estimator=template,
        **_LAG,
    )
    result = _fit(_data(values, weights), recipe, levels)
    expected = []
    for lead in (1, 2):
        if stacked:
            design = np.vstack(
                [
                    np.column_stack((values[:-h], np.full(len(values) - h, h)))
                    for h in (1, 2)
                ]
            )
            labels = np.concatenate([values[h:] for h in (1, 2)])
            weight = np.concatenate([weights[h:] for h in (1, 2)])
            query = [[values[-1], lead]]
        else:
            design = values[:-lead, None]
            labels = values[lead:]
            weight = weights[lead:]
            query = [[values[-1]]]
        keep = weight > 0
        fitted = base.clone(template).fit(
            design[keep], labels[keep], sample_weight=weight[keep]
        )
        same_leaf = fitted.apply(design[keep]) == fitted.apply(query)
        matches = same_leaf * weight[keep, None]
        mass = (matches / matches.sum(axis=0)).mean(axis=1)
        order = np.argsort(labels[keep])
        indices = np.searchsorted(mass[order].cumsum(), levels)
        expected.extend(labels[keep][order[indices]])
    np.testing.assert_array_equal(result.future.prediction, expected)


def _one_leaf():
    return ensemble.ExtraTreesRegressor(
        n_estimators=3, random_state=11, min_samples_leaf=100
    )


def test_probability_boundary():
    """A level at a jump includes the left value even with unequal masses."""
    levels = (0.50, np.nextafter(0.50, 1.0), 0.95)
    data = _data([99, 99] + [1, 2, 3] * 10, [0, 0] + [1, 2, 3] * 10)
    recipe = forecast.forest_quantiles(levels, estimator=_one_leaf(), **_LAG)
    result = _fit(data, recipe, levels)
    np.testing.assert_array_equal(result.future.prediction, [2, 3, 3] * 2)


def test_sample_probabilities(tmp_path):
    """Leaf sampling follows target weights and survives serialization."""
    data = _data([99] + [0, 1, 2] * 10, [1] + [0, 1, 3] * 10)
    recipe = forecast.forest_samples(
        estimator=_one_leaf(), samples=2048, **_LAG
    )
    levels = (0.15, 0.35, 0.85)
    result = _fit(data, recipe, levels)
    np.testing.assert_array_equal(result.future.prediction, [1, 2, 2] * 2)
    path = tmp_path / "archive"
    result.save(path)
    saved = forecast.AutoQuantiles.load(path)
    pd.testing.assert_frame_equal(result.future, saved.predict_quantiles(data))


@pytest.mark.parametrize("recursive", [False, True])
def test_uniform_and_zero_weights(recursive):
    """Equal positive weights reproduce unweighted fits and seeded draws."""
    template = ensemble.RandomForestRegressor(
        n_estimators=9, min_samples_leaf=3, random_state=11
    )
    data = _data(np.random.default_rng(8).normal(size=40), 3.5)
    levels = (0.10, 0.50, 0.90)
    recipe = (
        forecast.forest_samples(estimator=template, samples=200, **_LAG)
        if recursive
        else forecast.forest_quantiles(levels, estimator=template, **_LAG)
    )
    weighted = _fit(data, recipe, levels)
    plain = forecast.Predictor(2).fit_quantiles(
        data, {"forest": recipe}, quantiles=levels, windows=2, ensemble=False
    )
    pd.testing.assert_frame_equal(weighted.validation, plain.validation)
    pd.testing.assert_frame_equal(weighted.future, plain.future)
    with pytest.raises(ValueError, match="weight"):
        _fit(data.assign(weight=0.0), recipe, levels)
