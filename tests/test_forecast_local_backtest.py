# SPDX-License-Identifier: SUL-1.0
"""Check local and pooled backtests against identical origins and releases."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import _local_backtest
from falak_ml.forecast import catalog
from falak_ml.forecast import regression
from falak_ml.forecast import staggered


def _panel():
    days = pd.date_range("2024-01-01", periods=15)
    frame = pd.DataFrame(
        {
            "unique_id": ["a"] * 12 + ["b"] * 15,
            "ds": days[3:].append(days),
            "y": np.r_[4:16, 101:116].astype(float),
            "region": ["east"] * 12 + ["west"] * 15,
            "sensor": np.arange(27),
        }
    )
    frame["available_at"] = frame["ds"]
    # On the 12th the release for the 10th still blocks the 11th.
    frame.loc[6, "available_at"] = days[11]
    return frame


def _local(history, *, model="seasonal", known=(), **options):
    recipe = (
        catalog.model("seasonal", period=3)
        if model == "seasonal"
        else catalog.model("decomposable", seasonalities={}, changepoints=0)
    )
    options = {"windows": None, "step": None, "cutoffs": None, **options}
    return _local_backtest.backtest(
        history, recipe, horizon=2, freq="D", known=known, **options
    )


@pytest.mark.parametrize(
    "options",
    [
        {"windows": 3, "step": 1},
        {"cutoffs": ["2024-01-11", "2024-01-13"]},
        {
            "cutoffs": pd.DataFrame(
                {
                    "unique_id": ["b", "a", "b"],
                    "origin": ["2024-01-12", "2024-01-14", "2024-01-11"],
                }
            )
        },
        {},
    ],
)
def test_same_schedule_and_types_as_pooled(options):
    history = _panel().sample(frac=1, random_state=42)
    actual = _local(history, **options)
    pooled = staggered.backtest_staggered(
        history, regression(lags=(1,), windows=()), horizon=2, **options
    )
    assert actual.dtypes.equals(pooled.dtypes)
    pd.testing.assert_frame_equal(
        actual, pooled.assign(prediction=actual.prediction, model="seasonal")
    )


def test_delay_is_local_and_bridge_is_unscored():
    history = _panel()
    result = _local(history, cutoffs=["2024-01-12"])
    assert list(result.bridge) == [2, 2, 0, 0]
    assert list(result.horizon) == [1, 2, 1, 2]
    assert list(result.reference) == [9, 9, 111, 111]
    assert list(result.actual) == [12, 13, 112, 113]
    assert list(result.prediction) == [9, 7, 109, 110]
    # Neither withheld labels nor the other member's features reach the fit.
    history.loc[6:11, "y"] = -1e6
    history["sensor"] = np.nan
    updated = _local(history, cutoffs=["2024-01-12"])
    pd.testing.assert_series_equal(updated.prediction, result.prediction)


def _with_known():
    history = _panel()
    history["sale"] = history["ds"].dt.day % 2
    history["known_at"] = pd.Timestamp("2023-12-31")
    history["y"] += 100 * history["sale"]
    return history


def _covariate_forecast(history):
    return _local(
        history,
        model="decomposable",
        known=("sale",),
        cutoffs=["2024-01-12"],
    )


def test_future_feature_is_used_by_local_backtest():
    history = _with_known()
    baseline = _covariate_forecast(history)
    history.loc[8, "sale"] += 1
    change = _covariate_forecast(history).prediction - baseline.prediction
    assert change[0] > 50
    np.testing.assert_allclose(change[1:], 0)


@pytest.mark.parametrize("row", [1, 6, 8, 9])
def test_unreleased_covariates_block_training_bridge_and_scored_rows(row):
    history = _with_known()
    history.loc[row, "known_at"] = pd.Timestamp("2024-01-12")
    with pytest.raises(ValueError, match="known_at"):
        _covariate_forecast(history)


def test_rejects_unpublished_history_and_invalid_windows():
    history = _panel()
    history.loc[0, "available_at"] = pd.Timestamp("2024-01-12")
    with pytest.raises(ValueError, match="published history"):
        _local(history, cutoffs=["2024-01-12"])
    with pytest.raises(ValueError, match="cutoffs"):
        _local(history, cutoffs=["2024-01-12"], windows=2)
    with pytest.raises(ValueError, match="complete horizons"):
        _local(history, cutoffs=["2024-01-15"])
