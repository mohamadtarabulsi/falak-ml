# SPDX-License-Identifier: SUL-1.0
"""Keeps model selection, calibration and testing separate."""

import numpy as np
import pandas as pd
import pytest

from benchmarks import m4_global
from benchmarks import m4_holdout

_SPLIT = m4_global.Split("Test", 2, 5, "D")


def _history():
    random = np.random.default_rng(87)
    return {
        f"{index:02d}": random.uniform(1, 5, size=24 + index)
        for index in range(11)
    }


def test_calibration_has_no_vote_in_selection():
    """Changing the calibration block affects bounds but never the weights."""
    history = _history()
    changed = {name: series.copy() for name, series in history.items()}
    for values in changed.values():
        values[-2:] += 100
    first = m4_holdout.Forecasts.fit(_SPLIT, history)
    second = m4_holdout.Forecasts.fit(_SPLIT, changed)
    np.testing.assert_array_equal(first.weights, second.weights)
    assert (second.radii["seasonal"] > first.radii["seasonal"]).all()
    expected = []
    for values in history.values():
        scale = np.abs(values[5:-2] - values[:-7]).mean()
        expected.append(np.abs(values[-2:] - values[-7:-5]) / scale)
    np.testing.assert_allclose(
        first.radii["seasonal"], np.max(expected, axis=0)
    )


def test_scoring_cannot_change_predictions_or_bounds():
    """Recomputes each score from the reported rows and training scale."""
    history = _history()
    fitted = m4_holdout.Forecasts.fit(_SPLIT, history)
    labels = pd.DataFrame([[0.0, 200.0]] * len(history), index=list(history))
    rows = fitted.score(labels)
    repeated = fitted.score(labels + 30)
    columns = ["prediction", "lower", "upper", "ridge_weight"]
    pd.testing.assert_frame_equal(rows[columns], repeated[columns])
    assert len(rows) == 4 * len(history) * _SPLIT.horizon
    assert not rows.duplicated(["model", "unique_id", "lead"]).any()
    scales = {
        name: np.abs(values[5:] - values[:-5]).mean()
        for name, values in history.items()
    }
    scale = rows.unique_id.map(scales)
    np.testing.assert_allclose(
        rows.scaled_error, abs(rows.prediction - rows.actual) / scale
    )
    np.testing.assert_array_equal(
        rows.miss,
        np.sign(rows.actual - rows.reference)
        != np.sign(rows.prediction - rows.reference),
    )
    assert rows.coverage.equals(rows.actual.between(rows.lower, rows.upper))
    width = rows.upper - rows.lower
    excess = np.maximum(0, rows.lower - rows.actual) + np.maximum(
        0, rows.actual - rows.upper
    )
    np.testing.assert_allclose(rows.width, width / scale)
    np.testing.assert_allclose(
        rows.interval_score, (width + 20 * excess) / scale
    )
    with pytest.raises(ValueError, match="Test labels"):
        fitted.score(labels.iloc[::-1])
    with pytest.raises(ValueError, match="Test labels"):
        fitted.score(labels * np.nan)


def test_rejects_invalid_training_panels():
    history = _history()
    with pytest.raises(ValueError, match="sorted"):
        m4_holdout.Forecasts.fit(_SPLIT, dict(reversed(history.items())))
    with pytest.raises(ValueError, match="Too few"):
        m4_holdout.Forecasts.fit(_SPLIT, dict(list(history.items())[:8]))
