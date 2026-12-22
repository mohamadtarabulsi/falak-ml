# SPDX-License-Identifier: SUL-1.0
"""Forests take a third of the space on disk and predict the same numbers."""

import hashlib
import json
import struct

import numpy as np
import pandas as pd
import pytest
from sklearn import ensemble

from falak_ml.forecast import _forest_pack
from falak_ml.forecast import _tree_tables
from falak_ml.forecast import fitted
from falak_ml.forecast import persistence
from falak_ml.forecast import regression

_HEADER = struct.Struct("<8sI")
# Two trees: one split below another, then a single leaf.
_NODES = np.array(
    [[1, 0.1, 4], [0, 2.5, 2], [-1, 1, 0], [-1, 2, 0], [-1, 3, 0], [-1, 7, 0]],
    dtype=float,
)


def _fitted(estimator, **options):
    """Fits a forest on two noisy weekly patterns."""
    size = 80
    rows = np.random.default_rng(5).normal(size=(2, size))
    rows += 3 * (np.arange(size) % 7)
    data = pd.concat(
        pd.DataFrame(
            {
                "unique_id": name,
                "ds": pd.date_range("2025-01-01", periods=size),
                "y": row,
            }
        )
        for name, row in zip("ab", rows)
    )
    model = regression(estimator, lags=(1, 7), windows=(), ewm=(), **options)
    return fitted.fit_regression(data, model, horizon=2, freq="D")


@pytest.fixture(scope="module", name="forest")
def fixture_forest():
    return _fitted(ensemble.ExtraTreesRegressor(20, random_state=1))


def _header(path):
    """Reads the description at the start of an archive."""
    raw = path.read_bytes()
    _, size = _HEADER.unpack_from(raw)
    return json.loads(raw[_HEADER.size : _HEADER.size + size])


def test_rows_return_from_three_arrays():
    """Drops the positions of children and restores them."""
    arrays = _forest_pack.pack(_NODES, 2)
    assert arrays["features"].tolist() == [2, 1, 0, 0, 0, 0]
    assert arrays["features"].dtype == np.uint8
    assert arrays["leaves"].tolist() == [1, 2, 3, 7]
    result = _forest_pack.unpack(arrays)
    np.testing.assert_array_equal(result[1:], _NODES[1:])
    # The nearest 32-bit number to 0.1 is above it, so take the one below.
    assert float(np.float32(0.1)) > 0.1 > result[0, 1]
    above = np.nextafter(np.float32(result[0, 1]), np.float32(1))
    assert float(above) > 0.1


def test_thresholds_split_every_input_alike():
    """Inputs next to a threshold stay on their side of the split."""
    rng = np.random.default_rng(2)
    thresholds = rng.normal(size=200) * 10.0 ** rng.integers(-30, 30, 200)
    inputs = np.nextafter(
        thresholds.astype(np.float32)[:, None],
        np.array([-np.inf, 0, np.inf], dtype=np.float32),
    )
    for threshold, values in zip(thresholds, inputs):
        nodes = np.array([[0, threshold, 2], [-1, 1, 0], [-1, 2, 0]])
        packed = _forest_pack.unpack(_forest_pack.pack(nodes, 1))
        design = values.astype(float)[:, None]
        before = _tree_tables.Forest(nodes, 0.0, 1, True).predict(design)
        after = _tree_tables.Forest(packed, 0.0, 1, True).predict(design)
        np.testing.assert_array_equal(before, after)


@pytest.mark.parametrize(
    "nodes",
    [
        # The left part of the tree comes last.
        [[0, 1, 2], [-1, 1, 0], [0, 2, 2], [-1, 2, 0], [-1, 3, 0], [0, 0, 9]],
        [[0, 1e300, 2], [-1, 1, 0], [-1, 2, 0]],
    ],
    ids=["order", "threshold"],
)
def test_unusual_trees_keep_full_rows(nodes):
    """Trees that the short form cannot describe exactly are left alone."""
    assert _forest_pack.pack(np.array(nodes, dtype=float), 1) is None


@pytest.mark.parametrize("strategy", ["recursive", "direct"])
@pytest.mark.parametrize(
    "estimator",
    [
        ensemble.ExtraTreesRegressor(8, random_state=1),
        ensemble.RandomForestRegressor(5, max_leaf_nodes=9, random_state=1),
    ],
    ids=["extra", "best-first"],
)
def test_saved_forest_forecasts_the_same(tmp_path, estimator, strategy):
    """Compares every bit of the forecasts, also after a second save."""
    model = _fitted(estimator, strategy=strategy)
    persistence.save_regression(model, tmp_path / "one", data_only=True)
    loaded = persistence.load_regression(tmp_path / "one")
    persistence.save_regression(loaded, tmp_path / "two", data_only=True)
    assert "splits" in _header(tmp_path / "one")
    assert (tmp_path / "one").read_bytes() == (tmp_path / "two").read_bytes()
    pd.testing.assert_frame_equal(
        loaded.predict(), model.predict(), check_exact=True
    )


def test_files_of_earlier_releases_still_open(forest, tmp_path, monkeypatch):
    """Full rows of three doubles per node were the only form before."""
    persistence.save_regression(forest, tmp_path / "short")
    monkeypatch.setattr(_forest_pack, "pack", lambda nodes, width: None)
    persistence.save_regression(forest, tmp_path / "full")
    assert "splits" not in _header(tmp_path / "full")
    pd.testing.assert_frame_equal(
        persistence.load_regression(tmp_path / "full").predict(),
        persistence.load_regression(tmp_path / "short").predict(),
        check_exact=True,
    )
    sizes = [(tmp_path / name).stat().st_size for name in ("short", "full")]
    assert sizes[0] < 0.4 * sizes[1]


@pytest.mark.parametrize(
    "change",
    [
        {"splits": None},
        {"splits": True},
        {"splits": -1},
        {"splits": 10**9},
        {"average": False},
        {"version": 1},
    ],
    ids=str,
)
def test_changed_descriptions_are_rejected(forest, tmp_path, change):
    """A file cannot ask for other sizes than its arrays have."""
    path = tmp_path / "forest"
    persistence.save_regression(forest, path)
    raw = path.read_bytes()
    end = _HEADER.size + _HEADER.unpack_from(raw)[1]
    text = json.dumps(_header(path) | change).encode("ascii")
    raw = _HEADER.pack(b"FALAKREG", len(text)) + text + raw[end:-32]
    path.write_bytes(raw + hashlib.sha256(raw).digest())
    with pytest.raises(ValueError, match="Invalid regression archive"):
        persistence.load_regression(path)


def test_split_count_must_match_the_rows():
    """Reports arrays that do not belong together."""
    arrays = _forest_pack.pack(_NODES, 2)
    arrays["features"][1] = 0
    with pytest.raises(ValueError, match="disagree"):
        _forest_pack.unpack(arrays)
