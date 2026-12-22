# SPDX-License-Identifier: SUL-1.0
"""Check early stopping and leaf limits for portable histogram regressions."""

# pylint: disable=protected-access
import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import _booster_archive
from falak_ml.forecast import _tree_tables


def test_default_candidates(tmp_path):
    """Retains both catalog boosters even when their blend weights are zero."""
    data = pd.DataFrame(
        dict(
            ds=pd.date_range("2025-01-01", periods=65),
            y=10 + np.arange(65) * 0.05,
        )
    )
    names = ("ridge", "hist_boosting", "boosting")
    models = {name: forecast.model(name) for name in names}
    original = forecast.Predictor(3).fit(data, models, windows=2)
    assert original.weights["hist_boosting"] == 0
    path = tmp_path / "predictor.falak"
    original.save(path)
    loaded = forecast.Predictor.load(path)
    loaded.refit_full().save(path)
    retrained = forecast.Predictor.load(path)
    for name in original.model_names:
        expected = original.predict(model=name)
        for predictor in (loaded, retrained):
            pd.testing.assert_frame_equal(
                predictor.predict(model=name), expected, check_exact=True
            )


@pytest.mark.parametrize("stopping", ("auto", True, False))
def test_deep_histograms(tmp_path, stopping):
    """Allows skewed trees under the default 31-leaf budget."""
    data = pd.DataFrame(
        dict(
            ds=pd.date_range("2025-01-01", periods=650),
            y=np.random.default_rng(2).normal(size=650),
        )
    )
    recipe = forecast.model(
        "hist_boosting",
        estimator_kwargs=dict(
            early_stopping=stopping, max_iter=3, min_samples_leaf=2
        ),
    )
    fitted = forecast.fit_regression(data, recipe, horizon=3)
    trees = fitted._estimators[0]._predictors
    assert max(tree.nodes["depth"].max() for (tree,) in trees) > 8
    path = tmp_path / "regression.falak"
    forecast.save_regression(fitted, path)
    loaded = forecast.load_regression(path)
    assert loaded._model.estimator.get_params() == recipe.estimator.get_params()
    pd.testing.assert_frame_equal(
        fitted.predict(), loaded.predict(), check_exact=True
    )


@pytest.mark.parametrize(
    "name,value",
    [
        ("early_stopping", 0),
        ("early_stopping", 1),
        ("early_stopping", "true"),
        ("early_stopping", None),
        ("early_stopping", ["auto"]),
        ("max_depth", True),
        ("max_depth", 9),
        ("max_depth", 2.0),
        ("max_leaf_nodes", None),
        ("loss", "squared_error"),
        ("loss", "poisson"),
        ("loss", ["absolute_error"]),
    ],
)
def test_malformed_recipe(name, value):
    recipe = _booster_archive.describe(
        forecast.model("hist_boosting").estimator
    )
    recipe["parameters"][name] = value
    with pytest.raises(ValueError, match="Unsupported"):
        _booster_archive.restore(recipe)


def test_depth_guard_specific_to_histograms():
    """Conventional trees without a leaf budget still need a fixed depth."""
    recipe = _booster_archive.describe(forecast.model("boosting").estimator)
    recipe["parameters"]["max_depth"] = None
    with pytest.raises(ValueError, match="Unsupported"):
        _booster_archive.restore(recipe)


def _skewed(depth):
    return [[0, 0, 2 * i] for i in range(depth, 0, -1)] + [[-1, 0, 0]] * (
        depth + 1
    )


def test_individual_leaf_limits():
    """A small first tree cannot hide an oversized second tree."""
    forest = _tree_tables.Forest(
        np.array(_skewed(30) * 2), 0, 1, False, "hist_gradient_boosting"
    )
    assert len(forest.roots) == 2
    oversized = np.array(_skewed(1) + _skewed(31))
    with pytest.raises(ValueError, match="31 leaves"):
        _tree_tables.Forest(oversized, 0, 1, False, "hist_gradient_boosting")
