# SPDX-License-Identifier: SUL-1.0
"""Reference alignments and numerical checks for multigrid warping."""

import io

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import fast_dtw, plot_alignment
from falak_ml.forecast.dtw import dtw

_LEFT = [6, 0, 1, 3, 7, 4]
_RIGHT = [4, 5, 4, 6, 0, 6]


@pytest.mark.parametrize(
    "left,right,total,path",
    [
        (
            _LEFT,
            _RIGHT,
            18,
            [(0, 0), (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 5)],
        ),
        (
            [8, 6, 5, 5, 3, 3, 5],
            [8, 2, 8, 6, 1],
            17,
            [(0, 0), (1, 0), (2, 1), (3, 2), (4, 3), (5, 4), (6, 4)],
        ),
    ],
)
def test_reference(left, right, total, path):
    """Match Darts 0.48.1 dtw(..., multi_grid_radius=0) on integer data."""
    result = fast_dtw(left, right, radius=0)
    np.testing.assert_array_equal(result.path, path)
    assert result.distance == total > dtw(left, right).distance
    assert not result.path.flags.writeable


@pytest.mark.parametrize("n,m", [(1, 1), (2, 49), (15, 12), (58, 3), (17, 17)])
@pytest.mark.parametrize("radius", [0, np.int64(2), 20])
def test_vector_paths(n, m, radius):
    """Preserve both components while pooling odd and unequal lengths."""
    rng = np.random.default_rng(2)
    x, y = (rng.integers(-8, 8, length) for length in (n, m))
    scalar = fast_dtw(x, y, radius=radius)
    left, right = (np.column_stack([v, 2 * v]) for v in (x, y))
    match = fast_dtw(left, right, radius=radius)
    np.testing.assert_array_equal(match.path, scalar.path)
    assert match.distance == 3 * scalar.distance
    assert match.distance >= dtw(left, right).distance
    assert match.path[0].tolist() == [0, 0]
    assert match.path[-1].tolist() == [n - 1, m - 1]
    steps = np.diff(match.path, axis=0)
    assert np.isin(steps, [0, 1]).all() and steps.any(axis=1).all()
    a, b = match.warped()
    assert np.abs(a - b).sum() == match.distance


def test_base_case():
    """Recover the exact path if the short axis fits the base case."""
    x = np.array(_LEFT)
    for cost in ["euclidean", "squared_euclidean"]:
        exact = dtw(x, _RIGHT, cost=cost)
        match = fast_dtw(x, _RIGHT, radius=5, cost=cost)
        np.testing.assert_array_equal(match.path, exact.path)
        assert match.distance == exact.distance


def test_linear_work():
    """Count evaluated cells over all resolutions on shifted waves."""
    values = np.sin(np.arange(1_024) / 12)
    visited = 0

    def cost(a, b):
        nonlocal visited
        visited += 1
        return abs(a - b)

    match = fast_dtw(values, np.roll(values, 9), cost=cost)
    left, right = match.warped()
    assert match.distance == pytest.approx(np.abs(left - right).sum())
    assert len(values) < visited < 32 * len(values)


@pytest.mark.parametrize("value", [np.finfo(float).max, np.nextafter(0.0, 1.0)])
def test_numeric_limits(value):
    """Avoid overflow or underflow when averaging equal large or tiny values."""
    x = np.full(9, value)
    seen = []

    def trace(a, b):
        seen.append(a)
        return abs(a - b)

    assert fast_dtw(x, x, cost=trace).distance == 0
    assert set(seen) == {value}


@pytest.mark.parametrize("radius", [-1, 0.9, True, np.timedelta64(1, "D")])
def test_invalid_radius(radius):
    """Reject ambiguous sizes and negative values."""
    with pytest.raises(ValueError, match="radius"):
        fast_dtw(_LEFT, _RIGHT, radius=radius)


def test_invalid_alignment():
    """Apply the same input and cost checks at all resolutions."""
    panel = pd.DataFrame({"a": _LEFT, "b": _RIGHT})
    with pytest.raises(ValueError, match="Component"):
        fast_dtw(panel, panel[["b", "a"]])
    with pytest.raises(ValueError, match="finite"):
        fast_dtw([1, np.nan], _RIGHT)
    with pytest.raises(ValueError, match="Local cost"):
        fast_dtw(_LEFT, _RIGHT, cost=lambda a, b: -abs(a - b))


def test_plot():
    """Limit visible links, keeping both endpoints and all path rows."""
    pytest.importorskip("matplotlib")
    panel = pd.DataFrame({"a": _LEFT, "b": _RIGHT})
    match = fast_dtw(panel, panel.iloc[::-1], radius=0)
    figure = plot_alignment(match, component=1, max_links=2)
    overlay, path = figure.axes
    points = overlay.lines[0].get_xydata()
    assert points.shape == (6, 2)
    np.testing.assert_array_equal(
        points[[0, 1, 3, 4]], [[0, 4], [0, 6], [5, 6], [5, 4]]
    )
    np.testing.assert_array_equal(overlay.lines[1].get_ydata(), _RIGHT)
    np.testing.assert_array_equal(path.lines[-1].get_xydata(), match.path)
    output = io.BytesIO()
    figure.savefig(output, format="png")
    assert output.getvalue().startswith(b"\x89PNG")
    assert len(plot_alignment(dtw([2], [2])).axes) == 2


def test_plot_invalid():
    """Keep plot inputs unambiguous for single-component data."""
    match = fast_dtw(_LEFT, _RIGHT)
    with pytest.raises(ValueError, match="Alignment"):
        plot_alignment(match.path)
    with pytest.raises(ValueError, match="component"):
        plot_alignment(match, component=1)
    with pytest.raises(ValueError, match="max_links"):
        plot_alignment(match, max_links=1)
