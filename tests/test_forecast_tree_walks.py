# SPDX-License-Identifier: SUL-1.0
"""Check that the fast ways through saved trees reach the same leaves."""

# pylint: disable=protected-access
import copy
import pickle

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble

from falak_ml import forecast
from falak_ml.forecast import _booster_tables
from falak_ml.forecast import _tree_tables
from falak_ml.forecast import _tree_walks

_ENGINES = (
    "lightgbm",
    "xgboost",
    "catboost",
    "hist_gradient_boosting",
    "gradient_boosting",
    "random_forest",
    "extra_trees",
)


def _model(engine, leaves):
    """Returns 30 trees with about this many leaves each."""
    trees = {"n_estimators": 30, "random_state": 3}
    if engine == "lightgbm":
        lightgbm = pytest.importorskip("lightgbm")
        return lightgbm.LGBMRegressor(
            num_leaves=leaves,
            min_child_samples=2,
            n_jobs=1,
            verbose=-1,
            **trees,
        )
    depth = int(np.log2(leaves))
    if engine == "xgboost":
        xgboost = pytest.importorskip("xgboost")
        return xgboost.XGBRegressor(max_depth=depth, n_jobs=1, **trees)
    if engine == "catboost":
        catboost = pytest.importorskip("catboost")
        return catboost.CatBoostRegressor(
            depth=depth,
            thread_count=1,
            silent=True,
            allow_writing_files=False,
            **trees,
        )
    if engine == "hist_gradient_boosting":
        return ensemble.HistGradientBoostingRegressor(
            max_iter=30, max_leaf_nodes=min(leaves, 31), min_samples_leaf=2
        )
    if engine == "gradient_boosting":
        return ensemble.GradientBoostingRegressor(max_depth=depth, **trees)
    kind = {
        "random_forest": ensemble.RandomForestRegressor,
        "extra_trees": ensemble.ExtraTreesRegressor,
    }[engine]
    return kind(max_leaf_nodes=leaves, **trees)


def _forest(engine, model):
    if engine in ("lightgbm", "random_forest", "extra_trees"):
        return _tree_tables.convert(model)
    return _booster_tables.convert(model, engine)


def _slow(forest, design):
    """Follows each row through each tree alone and adds up the leaves."""
    if forest.average or forest.engine in (
        "xgboost",
        "catboost",
        "gradient_boosting",
    ):
        design = design.astype(np.float32)
    kind = np.float32 if forest.engine == "xgboost" else np.float64
    late = forest.engine in ("", "lightgbm", "catboost")
    result = []
    for row in design.astype(float).tolist():
        total = kind(0 if late else forest.intercept)
        for node in forest.roots:
            feature, value, right = forest.nodes[node].tolist()
            while feature >= 0:
                left = row[int(feature)] <= value
                if forest.engine == "xgboost":
                    left = row[int(feature)] < value
                node += 1 if left else int(right)
                feature, value, right = forest.nodes[node].tolist()
            total += kind(value)
        total = float(total) / (len(forest.roots) if forest.average else 1)
        result.append(total + forest.intercept if late else total)
    return np.array(result)


def _design(rows, seed=1):
    """Mixes numbers, few levels, a stand-in for missing and a constant."""
    rng = np.random.default_rng(seed)
    number = np.where(rng.random(rows) < 0.2, -999, rng.normal(size=rows))
    level = rng.integers(0, 4, rows)
    more = rng.normal(size=(rows, 3))
    return np.column_stack((number, level, more, np.zeros(rows)))


@pytest.mark.parametrize("leaves", [8, 32, 64, 128])
@pytest.mark.parametrize("engine", _ENGINES)
def test_same_bits_as_a_slow_walk(engine, leaves):
    design = _design(500)
    target = design[:, 1] * np.sin(design[:, 2]) + (design[:, 0] == -999)
    model = _model(engine, leaves).fit(design, target + design[:, 3] ** 2)
    forest = _forest(engine, model)
    # Values at a threshold and right beside it are the ones to get wrong.
    split = forest.nodes[forest.nodes[:, 0] >= 0]
    split = split[:: len(split) // 90 + 1]
    probes = _design(3 * len(split), seed=2)
    near = [
        np.nextafter(split[:, 1], -np.inf),
        split[:, 1],
        np.nextafter(split[:, 1], np.inf),
    ]
    column = np.tile(split[:, 0], 3).astype(int)
    probes[np.arange(len(probes)), column] = np.concatenate(near)
    expected = _slow(forest, probes)
    np.testing.assert_allclose(model.predict(probes), expected, rtol=1e-6)
    alone = [forest.predict(probes[i : i + 1])[0] for i in range(5)]
    np.testing.assert_array_equal(alone, expected[:5])
    assert isinstance(forest._walk._way, _tree_walks.Steps)
    np.testing.assert_array_equal(
        forest.predict(probes[5:200]), expected[5:200]
    )
    # Enough rows for more than one batch of 262,144 cells.
    copies = 9000 // len(probes) + 1
    np.testing.assert_array_equal(
        forest.predict(np.tile(probes, (copies, 1))), np.tile(expected, copies)
    )
    # Versions of a library grow trees of other sizes, so count the leaves.
    roots = forest._walk._trees[1]
    ends = np.append(roots[1:], len(forest.nodes))
    most = max(
        np.count_nonzero(forest.nodes[start:end, 0] < 0)
        for start, end in zip(roots, ends, strict=True)
    )
    way = _tree_walks.Masks if most <= 64 else _tree_walks.Steps
    assert isinstance(forest._walk._way, way)


def _mixed(rng, trees, splits):
    """Returns random trees whose parts lie in a mixed order.

    A left child follows its parent. Right children and the other trees may
    lie anywhere further down.
    """
    rows, waiting = [], [None] * trees
    while waiting:
        parent = waiting.pop(rng.integers(len(waiting)))
        if parent is not None:
            rows[parent][2] = len(rows) - parent
        for _ in range(min(splits, rng.integers(0, 4))):
            splits -= 1
            waiting.append(len(rows))
            rows.append([rng.integers(3), rng.integers(-3, 4), 0])
        rows.append([-1, rng.normal(), 0])
    return np.array(rows, dtype=float)


@pytest.mark.parametrize("trees, splits", [(1, 0), (3, 0), (1, 20), (9, 70)])
def test_any_valid_order_of_the_table(trees, splits):
    rng = np.random.default_rng(trees + splits)
    for _ in range(20):
        forest = _tree_tables.Forest(
            _mixed(rng, trees, splits), rng.normal(), 3, False
        )
        design = rng.integers(-8, 9, size=(30, 3)) / 2
        table = forest.nodes, forest.roots, False
        steps = _tree_walks.Steps(*table).values(design)
        masks = _tree_walks._masks(*table).values(design)
        assert steps.shape == (trees, 30)
        np.testing.assert_array_equal(steps, masks)
        np.testing.assert_array_equal(
            forest.predict(design), _slow(forest, design)
        )


def _comb(leaves):
    """Returns a tree with one more leaf for each threshold 0, 1, 2, ..."""
    rows = []
    for number in range(leaves - 1):
        rows += [[0, number, 2], [-1, number, 0]]
    return np.array(rows + [[-1, leaves - 1, 0]], dtype=float)


@pytest.mark.parametrize("leaves", [1, 2, 31, 32, 33, 63, 64, 65])
def test_number_of_leaves(leaves):
    design = np.arange(-1, 70, 0.5)[:, None]
    expected = np.clip(np.ceil(design[:, 0]), 0, leaves - 1)
    forest = _tree_tables.Forest(_comb(leaves), 0, 1, False)
    np.testing.assert_array_equal(forest.predict(design), expected)
    many = np.tile(design, (4, 1))
    np.testing.assert_array_equal(forest.predict(many), np.tile(expected, 4))
    way = _tree_walks.Masks if leaves <= 64 else _tree_walks.Steps
    assert isinstance(forest._walk._way, way)
    # A shallow tree next to a deep one.
    pair = _tree_tables.Forest(
        np.concatenate((_comb(leaves), _comb(2))), 0, 1, False
    )
    np.testing.assert_array_equal(
        pair.predict(many), np.tile(expected + (design[:, 0] > 0), 4)
    )


@pytest.mark.parametrize("inputs", [100, 101])
def test_many_inputs(inputs):
    """Looking up a table per input stops paying off with many inputs."""
    nodes = np.tile(_comb(2), (inputs, 1))
    nodes[::3, 0] = np.arange(inputs)
    forest = _tree_tables.Forest(nodes, 0, inputs, False)
    design = np.random.default_rng(2).normal(size=(600, inputs))
    np.testing.assert_array_equal(
        forest.predict(design), (design > 0).sum(axis=1)
    )
    way = _tree_walks.Masks if inputs == 100 else _tree_walks.Steps
    assert isinstance(forest._walk._way, way)


def test_tables_stay_small(monkeypatch):
    """Three thresholds of eight trees take four rows of eight numbers."""
    nodes = np.tile(_comb(4), (8, 1))
    table = nodes, np.arange(0, len(nodes), 7), False
    monkeypatch.setattr(_tree_walks, "_BYTES", 4 * 8 * 4)
    assert _tree_walks._masks(*table)
    monkeypatch.setattr(_tree_walks, "_BYTES", 4 * 8 * 4 - 1)
    assert _tree_walks._masks(*table) is None


def test_copies_leave_the_tables_out():
    forest = _tree_tables.Forest(_comb(9), 0.5, 1, False)
    before = pickle.dumps(forest)
    design = np.arange(1000)[:, None] / 100
    expected = forest.predict(design)
    assert pickle.dumps(forest) == before
    for other in (copy.deepcopy(forest), pickle.loads(before)):
        assert "_walk" not in vars(other)
        np.testing.assert_array_equal(other.predict(design), expected)


def _sales():
    """Has a category, days without a row and days without a value."""
    rng = np.random.default_rng(5)
    parts = []
    for number in range(45):
        ds = pd.date_range("2024-01-01", periods=90)
        y = 20 + number + 5 * np.sin(np.arange(90) / 3) + rng.normal(size=90)
        part = pd.DataFrame({"unique_id": f"s{number:02}", "ds": ds, "y": y})
        part["region"] = "north" if number % 3 else "south"
        part.loc[40, "y"] = np.nan
        parts.append(part.drop(index=[20, 21]))
    return pd.concat(parts, ignore_index=True)


@pytest.mark.parametrize("engine", _ENGINES)
def test_reopened_predictor(engine, tmp_path):
    if engine in ("lightgbm", "xgboost", "catboost"):
        pytest.importorskip(engine)
    models = forecast.tabular_models(
        14, families=[engine], strategies=["recursive"]
    )
    fit = forecast.Predictor(14, max_gap=2, categorical=["region"]).fit(
        _sales(), models, windows=1
    )
    path = tmp_path / "trees.falak"
    fit.save(path, data_only=True)
    again = forecast.Predictor.load(path)
    # The first call covers 45 series a day, 630 rows in all.
    for _ in range(2):
        pd.testing.assert_frame_equal(
            fit.predict(), again.predict(), rtol=1e-12
        )
