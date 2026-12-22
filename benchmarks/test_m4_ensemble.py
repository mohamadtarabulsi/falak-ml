# SPDX-License-Identifier: SUL-1.0
"""Offline checks for matched validation and scoring in the M4 comparison."""

import numpy as np
import pandas as pd
import pytest

from benchmarks import m4_ensemble as experiment
from benchmarks import m4_global

_TASK = m4_global.Split("Demo", 2, 2, "D")
_HISTORY = {"a": np.arange(-1.0, 8.0), "b": np.arange(-2.0, 6.0)}
_PERIODS = (1, 2)


def test_common_inputs_and_origins() -> None:
    """Verify both forecasts use only the cycle complete at each origin."""
    train = experiment.panel(_HISTORY, _TASK, _PERIODS)
    np.testing.assert_array_equal(train["y"][:8], np.arange(0.0, 8.0))
    validation, future = experiment.native(train, _TASK, _PERIODS)
    np.testing.assert_array_equal(validation.loc["a", "lag1"], [3, 3, 5, 5])
    np.testing.assert_array_equal(validation.loc["a", "lag2"], [2, 3, 4, 5])
    np.testing.assert_array_equal(future["lag2"], [6, 7, 4, 5])
    np.testing.assert_array_equal(future["global"], [7, 7, 5, 5])
    np.testing.assert_array_equal(future["equal"], [6.5, 7, 4.5, 5])
    np.testing.assert_array_equal(future["per_lead"], [7, 7, 5, 5])
    with pytest.raises(ValueError, match="Incomplete cycles"):
        experiment.panel(_HISTORY, _TASK, (1, 3))


def test_require_exact_candidates() -> None:
    """Reject drift in either grid, including shape-preserving swaps."""
    train = experiment.panel(_HISTORY, _TASK, _PERIODS)
    validation, future = experiment.native(train, _TASK, _PERIODS)
    native = validation, future
    other = future[["lag1", "lag2"]].assign(autogluon=future["equal"])
    result = experiment.match(native, (validation[::-1], other[::-1]))
    np.testing.assert_array_equal(result["autogluon"], result["equal"])
    with pytest.raises(AssertionError):
        experiment.match(native, (validation + 1, other))
    with pytest.raises(AssertionError):
        experiment.match(native, (validation, other + 1))
    with pytest.raises(ValueError, match="Mismatched"):
        experiment.match(native, (validation.iloc[1:], other))
    with pytest.raises(ValueError, match="Duplicate"):
        experiment.match(native, (pd.concat([validation] * 2), other))
    with pytest.raises(ValueError, match="non-finite"):
        experiment.match(native, (validation, other.assign(autogluon=np.nan)))


def test_errors_and_flat_directions() -> None:
    """Measure against last training value, scaling by full seasonal change."""
    dates = pd.date_range("2020-12-28", periods=2, freq="D")
    index = pd.MultiIndex.from_product([["a", "b"], dates])
    point = pd.DataFrame(
        {"autogluon": [7 + 1e-11, 6, 6, 7], "per_lead": [7, 6, 6, 7]},
        index=index,
    )
    test = pd.DataFrame([[7, 8], [8, 9]], index=["a", "b"])
    result = experiment.scores(_TASK, _HISTORY, point, test)
    np.testing.assert_allclose(result["mae"], [1, 2, 1, 2])
    np.testing.assert_allclose(result["mase"], [0.5, 1, 0.5, 1])
    np.testing.assert_array_equal(result["misses"], [1, 0, 1, 0])
    np.testing.assert_allclose(experiment.paired(result), [0, 0], atol=1e-11)
    with pytest.raises(ValueError, match="Unexpected IDs"):
        experiment.scores(_TASK, _HISTORY, point, test[::-1])
    with pytest.raises(ValueError, match="Invalid holdout"):
        experiment.scores(_TASK, _HISTORY, point, test.iloc[:, :1])
    with pytest.raises(ValueError, match="Seasonal scale"):
        experiment.scores(_TASK, dict(_HISTORY, a=np.ones(7)), point, test)
