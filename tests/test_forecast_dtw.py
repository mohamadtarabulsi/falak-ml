# SPDX-License-Identifier: SUL-1.0
"""Optimality, stability and window checks for dynamic time warping."""

import itertools

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.dtw import Alignment
from falak_ml.forecast.dtw import dtw
from falak_ml.forecast.dtw import dtw_distance
from falak_ml.forecast.dtw import itakura_window


def _paths(n, m, i=0, j=0):
    """Enumerates complete paths independently of the dynamic program."""
    if (i, j) == (n - 1, m - 1):
        yield [(i, j)]
        return
    for di, dj in ((0, 1), (1, 0), (1, 1)):
        if i + di < n and j + dj < m:
            for tail in _paths(n, m, i + di, j + dj):
                yield [(i, j), *tail]


def _verify(x, y, bounds, window):
    paths = [
        path
        for path in _paths(len(x), len(y))
        if all(bounds[i][0] <= j < bounds[i][1] for i, j in path)
    ]
    if not paths:
        for solver in (dtw, dtw_distance):
            with pytest.raises(ValueError, match="no complete monotone"):
                solver(x, y, window=window)
        return
    expected = min(
        sum(np.abs(x[i] - y[j]).sum() for i, j in path) for path in paths
    )
    result = dtw(x, y, window=window)
    assert list(map(tuple, result.path)) in paths
    assert result.distance == expected
    a, b = result.warped()
    assert np.abs(a - b).sum() == expected
    assert dtw_distance(x, y, window=window) == expected


@pytest.mark.parametrize("components", [1, 3])
def test_exhaustive_optimum(components):
    rng = np.random.default_rng(986)
    for n, m in itertools.product(range(1, 5), repeat=2):
        left = rng.integers(-3, 4, (n, components))
        right = rng.integers(-3, 4, (m, components))
        for radius in (0, 1, 2, 5):
            bounds = [(i - radius, i + radius + 1) for i in range(n)]
            _verify(left, right, bounds, radius)


def test_all_contiguous_windows_on_three_by_three_grid():
    left = np.array([3, 2, 5])
    right = np.array([1, 5, 2])
    ranges = list(itertools.combinations(range(4), 2))
    for bounds in itertools.product(ranges, repeat=3):
        _verify(left, right, bounds, lambda i, n, m, bands=bounds: bands[i])


def test_known_path_mapping_and_copies():
    left = pd.Series([1, 1, 3, 5, 2], index=[10, 11, 12, 13, 14])
    right = np.array([[1.0], [3.0], [5.0], [5.0], [1.0]])
    result = dtw(left, right)
    assert isinstance(result, Alignment)
    assert result.distance == 1.0
    assert result.mean_distance == pytest.approx(1.0 / 6)
    np.testing.assert_array_equal(
        result.path, [[0, 0], [1, 0], [2, 1], [3, 2], [3, 3], [4, 4]]
    )
    assert not result.path.flags.writeable
    right.fill(-10)
    a, b = result.warped()
    np.testing.assert_array_equal(a, [1, 1, 3, 5, 5, 2])
    np.testing.assert_array_equal(b, [[1], [1], [3], [5], [5], [1]])
    b.fill(-5)
    assert result.warped()[1][0, 0] == 1


def test_tie_breaking_prefers_diagonal_from_endpoint():
    result = dtw(np.zeros(3), np.zeros(5))
    np.testing.assert_array_equal(
        result.path, [[0, 0], [0, 1], [0, 2], [1, 3], [2, 4]]
    )


@pytest.mark.parametrize(
    ("name", "distance"),
    [("manhattan", 14), ("euclidean", 10), ("squared_euclidean", 50)],
)
def test_multivariate_costs(name, distance):
    left = pd.DataFrame({"east": [1, 2], "west": [5, 6]})
    right = left + [3, 4]
    assert dtw_distance(left, right, cost=name) == distance
    assert dtw(left, right, cost=name).distance == distance


def test_custom_vector_cost_and_input_order():
    def scaled_shortfall(left, right):
        assert not left.flags.writeable and not right.flags.writeable
        return max(0, left[0] - right[0]) + 2 * abs(left[1] - right[1])

    x, y = [[3, 4]], [[2, 0], [0, 4]]
    assert dtw_distance(x, y, cost=scaled_shortfall) == 12
    assert dtw_distance(y, x, cost=scaled_shortfall) == 8


@pytest.mark.parametrize("solver", [dtw, dtw_distance])
def test_only_band_is_evaluated(solver):
    pairs = []

    def count_cost(x, y):
        assert isinstance(x, float) and isinstance(y, float)
        pairs.append((x, y))
        return np.float64(abs(x - y))

    n = 2000
    solver(np.arange(n), np.arange(n), window=np.int64(1), cost=count_cost)
    assert len(pairs) == 3 * n - 2
    assert all(abs(i - j) <= 1 for i, j in pairs)


def test_itakura_normalizes_for_unequal_lengths():
    bound = itakura_window(2)
    bounds = [bound(i, 5, 7) for i in range(5)]
    assert bounds == [(0, 1), (1, 4), (2, 5), (3, 6), (6, 7)]
    left = [0, 1, 2, 3, 4]
    right = [0, 1, 1, 1, 2, 3, 4]
    result = dtw(left, right, window=bound)
    assert result.distance == 0
    assert all(bounds[i][0] <= j < bounds[i][1] for i, j in result.path)
    assert dtw_distance([1], [3], window=bound) == 2
    assert dtw_distance(right, left, window=bound) == 0


def test_slope_one_is_the_diagonal():
    assert dtw_distance([1, 1, 3], [1, 3, 3]) == 0
    assert dtw_distance([1, 1, 3], [1, 3, 3], window=itakura_window(1)) == 2
    for x, y in (([1], [1, 1]), ([1, 2, 3], [1, 2, 3, 4])):
        with pytest.raises(ValueError, match="no complete monotone"):
            dtw(x, y, window=itakura_window(1))


def test_nonoptimal_overflow_does_not_invalidate_a_finite_path():
    x = [1.0e308, -1.0e308]
    assert dtw_distance(x, x) == 0
    with pytest.raises(ValueError, match="float64"):
        dtw([1.0e308], [-1.0e308])
    with pytest.raises(ValueError, match="float64"):
        dtw([1.0e308], [0, 0])
    assert dtw_distance(
        [[1.0e200, 1.0e200]], [[0, 0]], cost="euclidean"
    ) == pytest.approx(np.sqrt(2.0) * 1.0e200)


@pytest.mark.parametrize(
    "bad",
    [
        [],
        np.zeros((2, 0)),
        np.zeros((1, 2, 1)),
        [True],
        [1 + 2j],
        ["1"],
        [np.nan],
        [np.inf],
        [2**53 + 1],
        np.ma.array([1, 2], mask=[False, True]),
        pd.DataFrame([[1, 2]], columns=["a", "a"]),
    ],
)
def test_invalid_data(bad):
    with pytest.raises(ValueError):
        dtw(bad, [1, 2])


def test_incompatible_components():
    frame = pd.DataFrame({"a": [1], "b": [2]})
    with pytest.raises(ValueError, match="name and order"):
        dtw(frame, frame[["b", "a"]])
    with pytest.raises(ValueError, match="same number of components"):
        dtw(frame, [0])


@pytest.mark.parametrize(
    "bad",
    [
        -1,
        True,
        1.5,
        lambda *_: 0,
        lambda *_: (0, True),
        lambda *_: (0, 1, 2),
        lambda *_: (1, 1),
        lambda *_: (-1, 2),
        lambda *_: (0, 3),
    ],
)
def test_invalid_windows(bad):
    with pytest.raises(ValueError, match="Window"):
        dtw([1, 2], [1, 2], window=bad)


@pytest.mark.parametrize("bad", [0.5, -1, np.inf, True])
def test_invalid_itakura_slope(bad):
    with pytest.raises(ValueError, match="max_slope"):
        itakura_window(bad)


@pytest.mark.parametrize(
    "bad", [True, -0.01, np.inf, np.nan, "3", [1], 10**500, 1 + 1j]
)
def test_invalid_custom_cost(bad):
    with pytest.raises(ValueError, match="Local cost"):
        dtw([1], [2], cost=lambda *_: bad)


def test_invalid_cost_name():
    with pytest.raises(ValueError, match="Unknown local cost"):
        dtw([1], [2], cost="unknown")
