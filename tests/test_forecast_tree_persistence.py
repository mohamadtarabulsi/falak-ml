# SPDX-License-Identifier: SUL-1.0
"""Check that portable trees reproduce independent native predictions."""

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble

from falak_ml.forecast import _tree_tables
from falak_ml.forecast.fitted import fit_regression
from falak_ml.forecast.persistence import load_regression, save_regression
from falak_ml.forecast.regression import regression


def _data(count=80):
    """Include different series scales for target standardization."""
    frames = [
        pd.DataFrame(
            {
                "unique_id": key,
                "ds": pd.date_range("2020-01-01", periods=count),
                "y": 100 * key + np.random.default_rng(key).normal(size=count),
            }
        )
        for key in (0, 7, 39)
    ]
    return pd.concat(frames, ignore_index=True)


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
@pytest.mark.parametrize(
    "estimator",
    [
        ensemble.RandomForestRegressor(n_estimators=8, random_state=7),
        ensemble.ExtraTreesRegressor(
            n_estimators=5, random_state=61, max_leaf_nodes=11
        ),
    ],
)
def test_portable_forests(strategy, estimator, tmp_path):
    frame = _data()
    update = frame.groupby("unique_id").tail(2)
    fit = fit_regression(
        frame.drop(update.index),
        regression(estimator, strategy=strategy, scale=True),
        horizon=10 if strategy == "recursive" else (2, 4, 8),
    )
    path = tmp_path / "forest.falak"
    save_regression(fit, path)
    loaded = load_regression(path)
    saved = loaded.predict()
    pd.testing.assert_frame_equal(fit.predict(), saved, check_exact=True)
    fit.update(update)
    loaded.update(update)
    pd.testing.assert_frame_equal(
        fit.predict(), loaded.predict(), check_exact=True
    )
    pd.testing.assert_frame_equal(
        saved, load_regression(path).predict(), check_exact=True
    )
    save_regression(loaded, path)
    pd.testing.assert_frame_equal(
        fit.predict(), load_regression(path).predict(), check_exact=True
    )


def test_native_booster_roundtrip(tmp_path):
    lightgbm = pytest.importorskip("lightgbm")
    estimator = lightgbm.LGBMRegressor(n_estimators=9, verbosity=-1, n_jobs=1)
    original = fit_regression(
        _data(), regression(estimator, scale=False), horizon=5
    )
    path = tmp_path / "boosted.falak"
    save_regression(original, path)
    loaded = load_regression(path)
    # Compare the complete numerical table with LightGBM's native predictor.
    # pylint: disable=protected-access
    model = original._estimators[0].booster_
    design = np.random.default_rng(9).uniform(
        -2, 800, (500, model.num_feature())
    )
    expected = model.predict(design, num_threads=1)
    np.testing.assert_array_equal(
        loaded._estimators[0].predict(design), expected
    )
    pd.testing.assert_frame_equal(
        loaded.predict(), load_regression(path).predict(), check_exact=True
    )


def test_reject_nonidentity_loss(tmp_path):
    lightgbm = pytest.importorskip("lightgbm")
    estimator = lightgbm.LGBMRegressor(
        n_estimators=2, objective="poisson", n_jobs=1, verbosity=-1
    )
    data = _data()
    data["y"] += 30
    fitted = fit_regression(data, regression(estimator, scale=False))
    with pytest.raises(ValueError, match="objective poisson"):
        save_regression(fitted, tmp_path / "bad.falak", data_only=True)


@pytest.mark.parametrize(
    "nodes",
    [
        [[0, 0.5, 2], [-1, 1, 0]],
        [[0, 0.5, 1], [-1, 1, 0]],
        [[0, 0.5, 2], [1, 0.5, 2], [-1, 1, 0], [-1, 1, 0]],
        [[-1, np.inf, 0]],
        [[-1, 1, 3]],
    ],
)
def test_invalid_tree_links(nodes):
    with pytest.raises(ValueError, match="tree|Tree"):
        _tree_tables.Forest(np.array(nodes, dtype=float), 0, 2, False)


def test_forest_threshold_rounding():
    nodes = np.array([[0, 1, 2], [-1, 11, 0], [-1, 22, 0]], dtype=float)
    table = _tree_tables.Forest(nodes, 0, 1, True)
    design = np.array([[1 + 1e-9], [1 + 1e-6]])
    np.testing.assert_array_equal(table.predict(design), [11, 22])
    with pytest.raises(ValueError, match="float32"):
        table.predict(np.array([[1e100]]))
    with pytest.raises(ValueError, match="finite"):
        table.predict(np.array([[np.nan]]))


class _Counted(np.ndarray):
    """Counts how many table cells are read."""

    cells = 0

    def __getitem__(self, key):
        result = super().__getitem__(key)
        _Counted.cells += np.size(result)
        return result


def test_finished_trees_are_not_read_at_every_level():
    """One deep tree must not repeat the work of many shallow ones."""
    depth, shallow = 40, 200
    chain = [
        row
        for level in range(depth)
        # Each left child is a leaf. Every other row goes on to the right.
        for row in ([0, level, 2], [-1, level, 0])
    ]
    nodes = [*chain, [-1, depth, 0], *[[-1, 1, 0]] * shallow]
    table = np.array(nodes, dtype=float).view(_Counted)
    forest = _tree_tables.Forest(table, 0.5, 1, False)
    _Counted.cells = 0
    rows = np.array([[-3.0], [0.0], [0.5], [17.5], [99.0]])
    expected = np.array([0, 0, 1, 18, depth]) + shallow + 0.5
    np.testing.assert_array_equal(forest.predict(rows), expected)
    assert _Counted.cells < 4 * len(rows) * (shallow + depth)
