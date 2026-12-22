# SPDX-License-Identifier: SUL-1.0
"""Checks the training-only scale and numeric limits of forecast errors."""

import math

import numpy as np
import pytest

from falak_ml import scaled_errors

_METRICS = (scaled_errors.mase, scaled_errors.rmsse)


def test_seasonal_scale_uses_history_only():
    """Historical errors are 1, -3, 2 and forecast errors are -2, 4."""
    options = {"history": [1, 6, 2, 3, 4], "season": 2}
    observed = [1000, 40]
    predicted = [1002, 36]
    assert scaled_errors.mase(observed, predicted, **options) == pytest.approx(
        3 / 2
    )
    assert scaled_errors.rmsse(observed, predicted, **options) == pytest.approx(
        math.sqrt(10 / (14 / 3))
    )


@pytest.mark.parametrize("metric", _METRICS)
def test_single_historical_pair_and_perfect_forecasts(metric):
    """The smallest usable history gives a well-defined denominator."""
    assert metric([4], [3], history=[4, 2]) == 0.5
    assert metric([4], [4], history=[4, 2]) == 0.0
    assert metric([4], [5], history=[1, 8, 2], season=np.uint64(2)) == 1.0


@pytest.mark.parametrize("metric", _METRICS)
@pytest.mark.parametrize("unit", [1e-200, 1e200])
def test_changing_units_preserves_score(metric, unit):
    """Squaring a difference in the original units would lose precision."""
    history = np.array([1, 4, 7, 6])
    actual = np.array([8, 6])
    predicted = np.array([7, 8])
    expected = metric(actual, predicted, history=history)
    assert metric(
        unit * actual, unit * predicted, history=unit * history
    ) == pytest.approx(expected)


@pytest.mark.parametrize("metric", _METRICS)
@pytest.mark.parametrize("prediction", [10, 20])
def test_exactly_seasonal_history_has_no_scale(metric, prediction):
    with pytest.raises(ValueError, match="scale is zero"):
        metric([10], [prediction], history=[1, 2, 1, 2], season=2)


@pytest.mark.parametrize("season", [True, np.bool_(True), 1.0, 0, -1, 2, 3])
def test_season_requires_at_least_one_pair(season):
    with pytest.raises(ValueError, match="season"):
        scaled_errors.mase([1], [2], history=[1, 2], season=season)


@pytest.mark.parametrize(
    ("actual", "predicted", "history", "name"),
    [
        ([], [], [1, 2], "actual"),
        ([[1]], [1], [1, 2], "actual"),
        ([np.nan], [1], [1, 2], "actual"),
        ([1], [1], [], "history"),
        ([1], [1], [1, -np.inf], "history"),
        ([1, 2], [3], [1, 2], "predicted"),
        ([1], [[1]], [1, 2], "predicted"),
        ([1], np.ma.array([1], mask=[True]), [1, 2], "predicted"),
    ],
)
def test_invalid_vectors(actual, predicted, history, name):
    with pytest.raises(ValueError, match=name):
        scaled_errors.rmsse(actual, predicted, history=history)


@pytest.mark.parametrize("metric", _METRICS)
def test_rejects_unrepresentable_ratio(metric):
    with pytest.raises(ValueError, match="range"):
        metric([1e200], [0], history=[1e-200, 0])
