# SPDX-License-Identifier: SUL-1.0
"""Individual forecast losses must reproduce the aggregate scorecards."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _history():
    return pd.DataFrame(
        {
            "model": "base",
            "unique_id": 3,
            "origin": pd.to_datetime(["2026-01-01", "2026-01-02"]),
            "ds": pd.Timestamp("2026-01-02"),
            "available_at": pd.Timestamp("2026-01-04"),
            "horizon": [2, 1],
            "actual": 5,
            "prediction": [5, 8],
            "reference": [6, 5],
        },
        index=[7, 7],
    )


def test_point_rows_reproduce_scores():
    """Two origins predict the same date with different references."""
    frame = _history().assign(lower=[5, np.nan], upper=[7, np.nan])
    original = frame.copy()
    rows = forecast.date_scores(frame, direction=True)
    pd.testing.assert_frame_equal(original, frame)
    assert rows["ds"].nunique() == 1
    assert rows["origin"].nunique() == 2
    assert rows["actual_direction"].tolist() == ["down", "flat"]
    assert rows["predicted_direction"].tolist() == ["down", "up"]
    assert rows["direction_miss"].tolist() == [False, True]
    assert rows["covered"].iloc[0]
    assert pd.isna(rows["covered"].iloc[1])
    card = forecast.scores(frame, direction=True, smape=True).iloc[0]
    assert rows["error"].mean() == card["bias"]
    assert rows["absolute_error"].mean() == card["mae"]
    assert np.sqrt(rows["squared_error"].mean()) == pytest.approx(card["rmse"])
    assert rows["smape"].mean() == card["smape"]
    assert rows["width"].mean() == card["mean_width"]
    assert rows["covered"].mean() == card["coverage"]
    assert rows["direction_miss"].mean() == card["miss_rate"]


def test_quantile_rows():
    """Compute pinball loss and inclusive coverage by lead and level."""
    frame = pd.concat(
        [
            _history().assign(quantile=0.75, prediction=[6, 9]),
            _history().assign(quantile=0.25, prediction=[1, 5]),
        ]
    )
    rows = forecast.date_scores(frame, direction=True)
    assert len(rows) == 4
    assert rows["prediction"].tolist() == [1, 6, 5, 9]
    assert rows["direction_miss"].tolist() == [False, True, False, True]
    assert rows["pinball"].tolist() == [1.0, 0.25, 0.0, 1.0]
    assert rows["coverage"].tolist() == [False, True, True, True]
    expected = forecast.distribution_scores(frame).set_index("quantile")
    metrics = ["coverage", "pinball"]
    pd.testing.assert_frame_equal(
        rows.groupby("quantile")[metrics].mean(), expected[metrics]
    )


def test_sample_rows():
    """A distribution contributes a single observation per origin."""
    frame = pd.concat(
        [
            _history().assign(sample=1, prediction=[6, 9]),
            _history().assign(sample=0, prediction=[1, 5]),
        ]
    )
    rows = forecast.date_scores(frame, direction=True)
    assert len(rows) == 2
    assert rows["actual_direction"].tolist() == ["down", "flat"]
    assert rows["p_down"].tolist() == [0.5, 0.0]
    assert rows["p_flat"].tolist() == [0.5, 0.5]
    assert rows["p_up"].tolist() == [0.0, 0.5]
    assert rows["crps"].tolist() == [1.25, 1.0]
    assert rows["brier"].tolist() == [0.5, 0.5]
    expected = forecast.distribution_scores(frame).iloc[0]
    assert rows["crps"].mean() == expected["crps"]
    assert rows["brier"].mean() == expected["brier"]


def test_reference_only_required_for_direction():
    """An unsigned point error needs no baseline."""
    frame = _history().drop(columns="reference")
    assert "direction_miss" not in forecast.date_scores(frame)
    with pytest.raises(ValueError, match="reference"):
        forecast.date_scores(frame, direction=True)
    with pytest.raises(ValueError, match="boolean"):
        forecast.date_scores(frame, direction=1)


@pytest.mark.parametrize(
    "invalid",
    [
        _history().iloc[:0],
        _history().drop(columns="actual"),
        _history().assign(prediction=1e200),
        _history().assign(available_at=pd.Timestamp("2025-01-01")),
        _history().assign(lower=7, upper=3),
        _history().assign(origin=pd.Timestamp("2026-01-01"), horizon=1),
        _history().assign(sample=[0, 1]),
    ],
)
def test_invalid_rows(invalid):
    with pytest.raises(ValueError):
        forecast.date_scores(invalid)
