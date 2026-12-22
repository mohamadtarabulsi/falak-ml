# SPDX-License-Identifier: SUL-1.0
"""Checks recursive reductions, panel alignment and publication delays."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.aggregate_baseline import aggregate_baseline


def _panel():
    """Returns shuffled date grids including duplicate row indices."""
    dates = pd.date_range("2025-01-01", periods=9)
    frame = pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": dates,
                    "y": np.array([99, 0, 2, 4, 6, 8, 10, 12, 14]) + offset,
                }
            )
            for name, offset in [("a", 0), ("b", 20)]
        ]
    ).sample(frac=1, random_state=4)
    return frame[frame.ds < dates[4]], frame[frame.ds >= dates[4]].drop(
        columns="y"
    )


def test_recursive_blocks():
    """The first two blocks change the input to the partial final block."""
    history, future = _panel()
    result = aggregate_baseline(3, block=2)(history, future, freq="D")
    pd.testing.assert_frame_equal(
        result.drop(columns="prediction"), future.reset_index(drop=True)
    )
    for name, rows in result.groupby("unique_id"):
        reference = np.array([2, 2, 8 / 3, 8 / 3, 22 / 9])
        np.testing.assert_allclose(
            rows.sort_values("ds").prediction,
            reference + (20 if name == "b" else 0),
        )


def test_mean_equivalence():
    """Recover the existing recursive moving average for single steps."""
    history, future = _panel()
    baseline = aggregate_baseline(3)
    reference = forecast.statistical_model("moving_average", window=3)
    pd.testing.assert_frame_equal(
        baseline(history, future, freq="D"),
        reference(history, future, freq="D"),
    )


@pytest.mark.parametrize("name", ["mean", "median", "min", "max", "sum"])
def test_builtin(name):
    """A single long block uses only the last observed window per ID."""
    history, future = _panel()
    model = aggregate_baseline(4, reducer=name, block=9)
    result = model(history, future, freq="D")
    expected = history.groupby("unique_id")["y"].agg(name)
    np.testing.assert_allclose(
        result.prediction, future.unique_id.map(expected)
    )


def test_custom():
    """Changing the input array inside a reducer cannot corrupt recursion."""
    history, future = _panel()
    original = history.copy()

    def first(values):
        value = values[0]
        values.fill(-999)
        return value

    model = aggregate_baseline(3, reducer=first)
    result = model(history, future, freq="D")
    for name, rows in result.groupby("unique_id"):
        np.testing.assert_array_equal(
            rows.sort_values("ds").prediction,
            np.array([0, 2, 4, 0, 2]) + (20 if name == "b" else 0),
        )
    pd.testing.assert_frame_equal(history, original)


def test_delayed_targets():
    """The two unreleased dates belong to prediction block one."""
    history, future = _panel()
    full = pd.concat([history, future.assign(y=999)]).reset_index(drop=True)
    full["available_at"] = full.ds + pd.Timedelta(days=2)
    model = aggregate_baseline(3, block=2)
    result = forecast.run(
        full,
        {"average": model},
        horizon=3,
        windows=1,
        ensemble=False,
        select=False,
    )
    observed = result.backtest.sort_values(["unique_id", "ds"])
    np.testing.assert_allclose(
        observed.prediction,
        [8 / 3, 8 / 3, 22 / 9, 20 + 8 / 3, 20 + 8 / 3, 20 + 22 / 9],
    )


def test_large_values():
    """Avoid overflow when the true result fits into a float."""
    history, future = _panel()
    history = history.assign(y=1e308)
    for name in ("mean", "median"):
        model = aggregate_baseline(4, reducer=name)
        result = model(history, future, freq="D")
        np.testing.assert_array_equal(result.prediction, 1e308)
    with pytest.raises(ValueError, match="finite"):
        aggregate_baseline(4, reducer="sum")(history, future, freq="D")


@pytest.mark.parametrize("value", [[1], True, 3j, np.nan, "1", np.inf])
def test_bad_reduction(value):
    """Reject accidental vector reductions and non-finite scalars."""
    with pytest.raises(ValueError, match="scalar|finite"):
        aggregate_baseline(3, reducer=lambda _: value)(*_panel(), freq="D")


@pytest.mark.parametrize(
    "kwargs",
    [{"window": 0}, {"block": True}, {"reducer": []}, {"reducer": "x"}],
)
def test_bad_settings(kwargs):
    """Validate parameters before consuming any history."""
    with pytest.raises(ValueError):
        aggregate_baseline(**kwargs)


def test_inputs():
    """Reject short windows and future targets."""
    history, future = _panel()
    with pytest.raises(ValueError, match="released"):
        aggregate_baseline(5)(history, future, freq="D")
    with pytest.raises(ValueError, match="history"):
        aggregate_baseline(3)(history, future.assign(y=1), freq="D")
