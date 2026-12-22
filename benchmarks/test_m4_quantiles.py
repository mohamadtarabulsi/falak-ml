# SPDX-License-Identifier: SUL-1.0
"""Checks the timing and scoring of the quantile comparison offline."""

import numpy as np
import pandas as pd
import pytest

from benchmarks import m4_quantiles


def test_candidates_use_distinct_cycles_and_empirical_errors():
    """The third lead advances two cycles but uses no future observations."""
    train = np.array([1, 2, 5, 8])
    points = m4_quantiles.candidates(train, 3, (2,))
    assert points.shape == (3, 3, 1)
    spread = np.array([4.2, 5.0, 5.8])
    np.testing.assert_allclose(points[0, :, 0], 5 + spread)
    np.testing.assert_allclose(points[1, :, 0], 8 + spread)
    np.testing.assert_allclose(points[2, :, 0], 5 + np.sqrt(2) * spread)
    with pytest.raises(ValueError, match="finite cycle"):
        m4_quantiles.candidates(train, 3, (4,))


def test_each_window_precedes_its_labels():
    """Changing both targets cannot affect an earlier prediction."""
    history = {"B": np.arange(20), "A": np.arange(30)}
    blocks, refs, labels = m4_quantiles.designs(history, 3, (1, 5))
    assert blocks.shape == (3, 2, 3, 3, 2)
    assert labels.shape == (2, 2, 3)
    np.testing.assert_array_equal(refs[:, 1, 0], [13, 16, 19])
    np.testing.assert_array_equal(labels[0, 0], [24, 25, 26])
    np.testing.assert_array_equal(labels[1, 1], [17, 18, 19])
    history["A"][-6:] = -1
    changed, _, _ = m4_quantiles.designs(history, 3, (1, 5))
    np.testing.assert_array_equal(blocks[0], changed[0])
    assert not np.array_equal(blocks[1], changed[1])
    with pytest.raises(ValueError, match="validation windows"):
        m4_quantiles.designs(history, 10, (1, 5))


def test_raw_crossings_remain_visible_in_scores():
    """Reports the supplied bounds and treats a flat forecast as a direction."""
    forecast = np.array([[[1, 2, 3], [3, 1, 1]]], dtype=float)
    history = {"A": np.array([2])}
    test = pd.DataFrame([[2, 4]], index=["A"])
    rows = m4_quantiles.scores("tiny", {"raw": forecast}, history, test)
    row = rows.iloc[0]
    assert row["misses"] == 1
    assert row["mae"] == 1.5
    assert row["covered"] == 0.5
    assert row["crossed"] == 1
    assert row["loss"] == pytest.approx(2 * (0.2 + 0.1 + 1.5 + 2.7) / 3)
    assert row["volume"] == 6
    with pytest.raises(ValueError, match="holdout"):
        m4_quantiles.scores("tiny", {}, history, test.rename(index={"A": "C"}))
    with pytest.raises(ValueError, match="forecast grid"):
        m4_quantiles.scores("tiny", {"bad": forecast[:, :1]}, history, test)
