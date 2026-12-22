# SPDX-License-Identifier: SUL-1.0
"""Managed count distributions on panels with staggered sales histories."""

import numpy as np
import pandas as pd
import pytest
from sklearn import linear_model

from falak_ml import forecast
from falak_ml.forecast import _auto_quantiles_recipes as recipes


def _demand():
    rng = np.random.default_rng(12)
    frames = []
    for key, length in (("first", 40), ("second", 31)):
        frames.append(
            pd.DataFrame(
                dict(
                    unique_id=key,
                    ds=pd.date_range(end="2025-04-30", periods=length),
                    y=rng.poisson(2, length) * rng.binomial(1, 0.7, length),
                )
            )
        )
    return pd.concat(frames, ignore_index=True)


def test_compare_count_laws_then_recompute_from_archive(tmp_path):
    """The three laws supply discrete quantiles at each requested lead."""
    demand = _demand()
    levels = (0.05, 0.5, 0.7)
    result = forecast.Predictor(2).fit_quantiles(
        demand, preset="counts", windows=2, quantiles=levels
    )
    names = ("poisson", "hurdle", "negative_binomial")
    assert set(result.model_names) == {*names, "quantile_ensemble"}
    selected = result.predict_quantiles(models=names)
    assert len(selected) == len(names) * len(levels) * 2 * 2
    assert set(selected["quantile"]) == set(levels)
    assert (selected.prediction >= 0).all()
    np.testing.assert_array_equal(
        selected.prediction, selected.prediction.round()
    )
    path = tmp_path / "counts.falak"
    result.save(path)
    restored = forecast.AutoQuantiles.load(path)
    pd.testing.assert_frame_equal(restored.leaderboard, result.leaderboard)
    pd.testing.assert_frame_equal(
        restored.predict_quantiles(demand, models=result.model_names),
        result.predict_quantiles(models=result.model_names),
    )


@pytest.mark.parametrize(
    "recipe",
    [
        forecast.poisson_quantiles(lags=(1,), strategy="stacked"),
        forecast.poisson_samples(samples=9, seed=2, ewm=()),
        forecast.hurdle_quantiles(dispersion=0.03, calendar=False),
        forecast.hurdle_samples(dispersion=0, samples=10, seed=4),
        forecast.negative_binomial_quantiles(penalty=0.2, windows=(3, 6)),
        forecast.negative_binomial_samples(dispersion=0.4, samples=7, seed=3),
    ],
)
def test_recipe_replay_preserves_conditional_forecast(recipe):
    """Nondefault rates, dispersion and random seeds survive replay."""
    data = _demand()
    restored, (kind, labels) = recipes.decode(recipes.encode(recipe), (0.5,))
    expected = forecast.probabilistic(data, {"model": recipe}, horizon=2)
    actual = forecast.probabilistic(data, {"model": restored}, horizon=2)
    pd.testing.assert_frame_equal(actual, expected)
    assert set(labels) == set(actual[kind])


@pytest.mark.parametrize(
    "recipe",
    [
        forecast.poisson_model(),
        forecast.poisson_quantiles(estimator=linear_model.PoissonRegressor()),
        forecast.hurdle_samples(occurrence=linear_model.LogisticRegression()),
        forecast.hurdle_quantiles(size=linear_model.PoissonRegressor()),
    ],
)
def test_reject_incompatible_or_custom_estimators(recipe):
    """Saving cannot silently replace a supplied estimator with defaults."""
    with pytest.raises(ValueError):
        recipes.encode(recipe)


@pytest.mark.parametrize(
    "override",
    [
        {"levels": [0.1, 0.2]},
        {"levels": [0.5, 0.1]},
        {"levels": None, "paths": 100_001, "seed": 2},
        {"name": "unknown"},
        {"seed": 2},
    ],
)
def test_reject_corrupt_count_distribution(override):
    """Reject unknown recipes and disagreement with the quantile grid."""
    spec = recipes.encode(forecast.hurdle_quantiles())
    with pytest.raises(ValueError):
        recipes.decode({**spec, **override}, (0.5,))


def test_cannot_restore_recursive_poisson_as_direct():
    """Replaying draws needs the same autoregressive feature feedback."""
    spec = recipes.encode(forecast.poisson_samples())
    spec["parameters"]["strategy"] = "direct"
    with pytest.raises(ValueError):
        recipes.decode(spec, (0.5,))


def test_limit_count_design_width_before_rebuilding():
    """A saved recipe cannot allocate an oversized lag matrix."""
    spec = recipes.encode(forecast.poisson_quantiles())
    spec["parameters"]["lags"] = list(range(1, 4098))
    with pytest.raises(ValueError, match="Too many count features"):
        recipes.decode(spec, (0.5,))
