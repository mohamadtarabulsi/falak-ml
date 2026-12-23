# SPDX-License-Identifier: SUL-1.0
"""Checks how histories with a sudden change of level are prepared."""

import numpy as np
import pytest

from falak_ml.forecast import _level_jumps


def _week(count: int) -> np.ndarray:
    """Builds daily sales with a weekly cycle around 100."""
    return 100 + 20 * np.sin(2 * np.pi * np.arange(count) / 7)


def test_factor():
    """Rows before the jump keep their percentages at the new level."""
    values = _week(400)
    values[340:] *= 3
    np.testing.assert_allclose(
        _level_jumps.leveled(values[None])[0], 3 * _week(400)
    )


@pytest.mark.parametrize("level", [80, 100])
def test_shift(level):
    """Movements that stay the same, or negative values, mean a difference."""
    values = _week(400) - level
    values[340:] += 500
    actual = _level_jumps.leveled(values[None])[0]
    np.testing.assert_allclose(actual, _week(400) - level + 500)


def test_rows_far_above_the_old_level():
    """Old rows are shifted if a factor would blow them up."""
    values = np.concatenate((np.full(500, 100.0), np.full(300, 1.0)))
    values = np.concatenate((values, np.full(20, 50.0)))
    actual = _level_jumps.leveled(values[None])[0]
    assert actual.max() == 149
    np.testing.assert_array_equal(actual[500:], 50)


@pytest.mark.parametrize(
    "values",
    [
        _week(400),
        _week(400) + np.arange(400),
        np.random.default_rng(3).normal(size=400).cumsum(),
        np.full(400, 5.0),
        np.where(np.arange(400) == 399, 900, _week(400)),
        _week(20),
    ],
    ids=["season", "trend", "walk", "constant", "last row", "short"],
)
def test_no_jump(values):
    """Usual movements leave the history as it is."""
    np.testing.assert_array_equal(_level_jumps.leveled(values[None])[0], values)


def test_outage():
    """A change shorter than the given number of rows stays."""
    values = _week(400)
    values[-12:] = 0
    kept = _level_jumps.leveled(values[None], first=24)
    np.testing.assert_array_equal(kept[0], values)
    assert _level_jumps.leveled(values[None])[0].max() < 50


def test_end():
    """After 256 rows at the new level the network can judge by itself."""
    values = np.repeat([100.0, 300.0], [400, 256])
    values += np.tile([0, 1], 328)
    assert _level_jumps.leveled(values[None]).min() > 298
    values = np.append(values, 300.0)
    np.testing.assert_array_equal(_level_jumps.leveled(values[None])[0], values)
