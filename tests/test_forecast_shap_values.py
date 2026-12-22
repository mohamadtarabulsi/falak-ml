# SPDX-License-Identifier: SUL-1.0
"""Checks Shapley values against known gains and exact coalition averages."""

import itertools

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble
from sklearn import linear_model
from sklearn import tree

from falak_ml.forecast import _shap_values
from falak_ml.forecast import _tree_tables
from falak_ml.forecast.fitted import preprocess_regression
from falak_ml.forecast.persistence import load_regression, save_regression
from falak_ml.forecast.regression import regression
from falak_ml.forecast.shap_values import shap_values


def _panel():
    """Two staggered histories with different centers and scales."""
    days = np.arange(30)
    data = pd.DataFrame(
        {
            "unique_id": "east",
            "ds": pd.date_range("2024-04-01", periods=30),
            "y": 10 + days * 0.2 + np.sin(days),
            "kind": "retail",
        }
    )
    other = data.iloc[4:].assign(
        unique_id="west", y=100 - data.y * 3, kind="office"
    )
    return pd.concat([data, other], ignore_index=True)


def _check(result, predicted):
    """Each prediction is recovered from a single baseline and local terms."""
    keys = ["unique_id", "ds", "horizon"]
    assert not result.duplicated(keys + ["feature"]).any()
    summaries = result.groupby(keys, sort=False)
    np.testing.assert_array_equal(
        summaries.size().index, pd.MultiIndex.from_frame(predicted[keys])
    )
    np.testing.assert_allclose(
        summaries.base_value.first() + summaries.contribution.sum(),
        predicted.prediction,
        atol=1e-10,
    )
    np.testing.assert_allclose(
        summaries.prediction.first(), predicted.prediction
    )


def test_linear_units_and_zero_weight():
    frame = pd.DataFrame(
        {
            "unique_id": "shop",
            "ds": pd.date_range("2024-03-01", periods=6),
            "y": np.arange(6),
            "weight": [1, 0, 1, 1, 1, 1],
        }
    )
    model = regression(
        lags=(1,), windows=(), ewm=(), calendar=False, scale=False
    )
    design = preprocess_regression(frame, model, sample_weight="weight")
    fitted = design.fit(linear_model.LinearRegression())
    result = shap_values(fitted, design, 3)
    _check(result, fitted.predict(3))
    assert result.n_background.tolist() == [4] * 3
    assert set(result.method) == {"linear"}
    assert set(result.feature) == {"lag1"}
    np.testing.assert_allclose(result.base_value, 3.5)
    np.testing.assert_allclose(result.value, [5, 6, 7])
    np.testing.assert_allclose(result.contribution, [2.5, 3.5, 4.5])


@pytest.mark.parametrize("strategy", ["stacked", "direct", "recursive"])
def test_update_subset_transfer_and_reload(strategy, tmp_path):
    data = _panel()
    model = regression(strategy=strategy)
    leads = 3 if strategy == "recursive" else [1, 3]
    design = preprocess_regression(
        data, model, horizon=leads, categorical=["kind"]
    )
    fitted = design.fit()
    updates = data.groupby("unique_id").tail(1).assign(ds="2024-05-01")
    fitted.update(updates)
    summary = shap_values(fitted, design)
    assert set(summary.method) == {"linear"}
    _check(summary, fitted.predict())
    category = summary[summary.feature == "category_kind"]
    assert set(category.value) == {"retail", "office"}
    assert not summary.feature.str.contains("=").any()
    subset = fitted.subset(["east"])
    shorter = shap_values(subset, design, 1)
    _check(shorter, subset.predict(1))
    pd.testing.assert_frame_equal(shorter, summary.iloc[: len(shorter)])
    history = pd.concat([data, updates])
    transferred = fitted.transfer(
        history[history.unique_id == "west"].assign(unique_id="north")
    )
    _check(shap_values(transferred, design), transferred.predict())
    path = tmp_path / "state.falak"
    save_regression(fitted, path)
    loaded = load_regression(path)
    pd.testing.assert_frame_equal(summary, shap_values(loaded, design))


def test_future_features_keep_normal_release_checks():
    data = _panel().assign(promo=0.0, known_at="2024-01-01")
    design = preprocess_regression(
        data, regression(strategy="direct"), horizon=[1, 3], known=["promo"]
    )
    fitted = design.fit()
    future = fitted.make_future_dataframe().assign(
        promo=[0.0, 1.0, 0.0, 1.0], known_at="2024-04-30"
    )
    result = shap_values(fitted, design, future=future)
    _check(result, fitted.predict(future=future))
    assert result[result.feature == "known_promo"].value.tolist() == [
        0,
        1,
        0,
        1,
    ]
    with pytest.raises(ValueError, match="known_at"):
        shap_values(
            fitted, design, future=future.assign(known_at=fitted.origin)
        )


def _exhaustive(estimator, reference, row, players):
    """Computes each change explicitly for every possible arrival order."""
    size = players.max() + 1
    totals = []
    for order in itertools.permutations(range(size)):
        design = reference.copy()
        previous = estimator.predict(design).mean()
        gains = np.empty(size)
        for player in order:
            columns = players == player
            design[:, columns] = row[columns]
            value = estimator.predict(design).mean()
            gains[player] = value - previous
            previous = value
        totals.append(gains)
    return np.mean(totals, axis=0)


@pytest.mark.parametrize(
    ("estimator", "method"),
    [
        (
            ensemble.RandomForestRegressor(n_estimators=4, random_state=29),
            "tree",
        ),
        (ensemble.ExtraTreesRegressor(n_estimators=4, random_state=5), "tree"),
        (tree.DecisionTreeRegressor(random_state=13), "exact"),
        (linear_model.Ridge(), "linear"),
    ],
)
def test_agrees_with_all_orders_including_grouped_columns(estimator, method):
    rng = np.random.default_rng(2)
    rows = rng.normal(size=(120, 4))
    rows[:, 1] = rows[:, 1] > 0
    rows[:, 2] = 1 - rows[:, 1]
    target = (rows[:, 0] ** 2 + rows[:, 1]) * rows[:, 3] + rows[:, 2]
    estimator.fit(rows, target)
    players = np.array([0, 1, 1, 2])
    background = rows[:70]
    game = _shap_values.Game(estimator, background, players, 1, 0)
    assert game.method == method
    expected = [
        _exhaustive(estimator, background, row, players) for row in rows[-3:]
    ]
    np.testing.assert_allclose(
        game.contributions(rows[-3:]), expected, atol=1e-12
    )


def test_one_walk_explains_many_rows(monkeypatch):
    """Rows share each pass over the trees and keep their own shares."""
    rng = np.random.default_rng(12)
    rows = rng.normal(size=(500, 6))
    target = rows[:, 0] * rows[:, 1] + np.sin(3 * rows[:, 2])
    estimator = ensemble.RandomForestRegressor(32, random_state=0)
    estimator.fit(rows, target)
    game = _shap_values.Game(estimator, rows[:9], np.arange(6), 1, 0)
    single = np.concatenate([game.contributions(row[None]) for row in rows])
    walks = []
    walk = game.paths._walk  # pylint: disable=protected-access

    def count(part):
        walks.append(len(part))
        return walk(part)

    monkeypatch.setattr(game.paths, "_walk", count)
    together = game.contributions(rows)
    assert walks == [257, 243]
    np.testing.assert_allclose(together, single, atol=1e-13)
    np.testing.assert_allclose(
        game.base + together.sum(axis=1), estimator.predict(rows)
    )


def test_forest_rows_are_rounded_like_scikit_learn():
    """A value just above a limit takes the left side after rounding."""
    rows = np.array([[0.0], [1.0], [2.0], [3.0]])
    estimator = ensemble.RandomForestRegressor(1, bootstrap=False)
    estimator.fit(rows, np.array([0.0, 0.0, 8.0, 8.0]))
    close = np.array([[1.5 + 1e-12]])
    assert estimator.predict(close) == [0.0]
    game = _shap_values.Game(estimator, rows, np.arange(1), 1, 0)
    np.testing.assert_allclose(game.contributions(close), [[-4.0]])


def test_restored_forest_and_seeded_background(tmp_path):
    design = preprocess_regression(_panel(), categorical=["kind"])
    fitted = design.fit(
        ensemble.RandomForestRegressor(n_estimators=5, random_state=5)
    )
    result = shap_values(fitted, design, 2, max_background=8)
    assert set(result.method) == {"tree"}
    _check(result, fitted.predict(2))
    archive = tmp_path / "trees.falak"
    save_regression(fitted, archive)
    loaded = load_regression(archive)
    pd.testing.assert_frame_equal(
        result, shap_values(loaded, design, 2, max_background=8)
    )


def test_seeded_permutations_add_up():
    design = preprocess_regression(_panel())
    fitted = design.fit(tree.DecisionTreeRegressor(random_state=5))
    result = shap_values(fitted, design, 2, permutations=7)
    assert set(result.method) == {"permutation"}
    _check(result, fitted.predict(2))
    pd.testing.assert_frame_equal(
        result, shap_values(fitted, design, 2, permutations=7)
    )


def test_additive_forest_and_generic_fallback(monkeypatch):
    nodes = np.array(
        [
            [0, 0.0, 2],
            [-1, 1, 0],
            [-1, 4, 0],
            [0, 1.5, 2],
            [-1, 1, 0],
            [-1, 3, 0],
        ]
    )
    learner = _tree_tables.Forest(nodes, 10.0, 1, False)
    background = np.array([[-1.0], [1.0]])
    rows = np.array([[2.0]])

    def unsupported(_):
        raise ValueError("Unsupported tree options")

    # Two additive stumps predict 12 and 15 for the background and 17 here.
    for method in ["tree", "exact"]:
        game = _shap_values.Game(learner, background, np.array([0]), 1, 0)
        assert game.method == method
        assert game.base == 13.5
        np.testing.assert_allclose(game.contributions(rows), [[3.5]])
        monkeypatch.setattr(_tree_tables, "convert", unsupported)


class _BatchDependent(linear_model.LinearRegression):
    """Uses other observations in the prediction batch."""

    def predict(self, X):
        return super().predict(X) + len(X)


def test_nonadditivity_is_reported():
    design = preprocess_regression(
        _panel(), regression(lags=(1,), windows=(), ewm=(), calendar=False)
    )
    with pytest.raises(ValueError, match="deterministic"):
        shap_values(design.fit(_BatchDependent()), design)


def test_checks_design_compatibility_and_parameters():
    data = _panel()
    design = preprocess_regression(data)
    fitted = design.fit()
    with pytest.raises(TypeError, match="FittedRegression"):
        shap_values(design, design)
    with pytest.raises(TypeError, match="background"):
        shap_values(fitted, data)
    with pytest.raises(ValueError, match="origin"):
        shifted = data.assign(ds=data.ds + np.timedelta64(1, "D"))
        shap_values(fitted, preprocess_regression(shifted))
    with pytest.raises(ValueError, match="original prepared"):
        shap_values(fitted, preprocess_regression(data, horizon=2))
    with pytest.raises(ValueError, match="original training"):
        shap_values(fitted, preprocess_regression(data.iloc[1:]))
    for key, value in [
        ("seed", -1),
        ("seed", True),
        ("permutations", 0),
        ("max_background", False),
    ]:
        with pytest.raises(ValueError, match=key):
            shap_values(fitted, design, **{key: value})
