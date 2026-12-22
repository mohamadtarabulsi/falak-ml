# SPDX-License-Identifier: SUL-1.0
"""Checks drift, block alignment and delayed reporting on regular panels."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.aggregate_baseline import aggregate_baseline
from falak_ml.forecast.rolling_drift import rolling_drift


def _panel(horizon=5):
    """Makes a shuffled panel with different levels and duplicate indices."""
    dates = pd.date_range("2024-01-01", periods=5 + horizon)
    frame = pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": name,
                    "ds": dates,
                    "y": np.array([99, 2, 8, 6, 12] + [999] * horizon) + offset,
                }
            )
            for name, offset in [("east", 0), ("west", 30)]
        ]
    ).sample(frac=1, random_state=518)
    return frame[frame.ds < dates[5]], frame[frame.ds >= dates[5]].drop(
        columns="y"
    )


@pytest.mark.parametrize(
    "model,reference",
    [
        (rolling_drift(4, block=3), [46 / 3, 56 / 3, 22, 76 / 3, 86 / 3]),
        (
            rolling_drift(4, block=3, align_end=True),
            [46 / 3, 56 / 3, 206 / 9, 244 / 9, 282 / 9],
        ),
        (rolling_drift(4, block=6, damping=0), [12] * 5),
        (
            aggregate_baseline(4, block=3, align_end=True),
            [7, 7, 8, 8, 8],
        ),
        (
            aggregate_baseline(
                4, reducer=lambda row: row[0], block=3, align_end=True
            ),
            [2, 2, 6, 6, 6],
        ),
    ],
)
def test_blocks(model, reference):
    """A short first block changes the history for the final full block."""
    history, future = _panel()
    result = model(history, future, freq="D")
    pd.testing.assert_frame_equal(
        result.drop(columns="prediction"), future.reset_index(drop=True)
    )
    for name, series in result.groupby("unique_id"):
        np.testing.assert_allclose(
            series.sort_values("ds").prediction,
            np.array(reference) + (30 if name == "west" else 0),
        )


def test_damped_blocks():
    """Each block restarts the geometric decay using the updated slope."""
    history, future = _panel()
    result = rolling_drift(3, damping=0.5, block=2)(history, future, freq="D")
    np.testing.assert_allclose(
        result[result.unique_id == "east"].sort_values("ds").prediction,
        [13, 13.5, 13.875, 14.0625, 14.203125],
    )


def test_delay():
    """Two unreleased targets take up two steps of the five-step forecast."""
    history, future = _panel()
    frame = pd.concat([history, future.assign(y=999)]).reset_index(drop=True)
    frame["available_at"] = frame.ds + pd.Timedelta(2, "D")
    model = rolling_drift(4, block=3, align_end=True)
    result = forecast.run(
        frame,
        {"trend": model},
        horizon=3,
        windows=1,
        ensemble=False,
        select=False,
    )
    observed = result.backtest.sort_values(["unique_id", "ds"])
    expected = np.array([206, 244, 282]) / 9
    np.testing.assert_allclose(
        observed.prediction, np.r_[expected, expected + 30]
    )


def test_large_values():
    """Some valid forecasts have endpoint differences larger than float64."""
    history, future = _panel(horizon=1)
    history["y"] = np.where(history.ds == history.ds.max(), 1.1e308, -1.1e308)
    result = rolling_drift(4, damping=0.5)(history, future, freq="D")
    np.testing.assert_allclose(result.prediction, (4 / 3) * 1.1e308)
    with pytest.raises(ValueError, match="finite"):
        rolling_drift(2)(history, future, freq="D")


@pytest.mark.parametrize(
    "value", [None, True, -1, 1.1, np.nan, np.timedelta64(1, "ns")]
)
def test_damping(value):
    """A damping factor must be a finite real number from zero to one."""
    with pytest.raises(ValueError, match="damping"):
        rolling_drift(damping=value)


@pytest.mark.parametrize("factory", [rolling_drift, aggregate_baseline])
def test_settings(factory):
    """Validate switches and counts before consuming observations."""
    with pytest.raises(ValueError, match="align_end"):
        factory(align_end="False")
    with pytest.raises(ValueError, match="block"):
        factory(block=0)


def test_window():
    """Drift needs both endpoints of the requested released history."""
    with pytest.raises(ValueError, match="window"):
        rolling_drift(1)
    with pytest.raises(ValueError, match="released"):
        rolling_drift(6)(*_panel(), freq="D")
