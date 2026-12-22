# SPDX-License-Identifier: SUL-1.0
"""Checks group direction against the total visible at forecast time."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

_GROUPS = {"north": ["harbor", "park"]}


def _swapped(history, future, *, freq):
    """Predicts the change of the other store for each store."""
    latest = forecast.seasonal(1)(history, future, freq=freq)
    latest["prediction"] += latest["unique_id"].map({"harbor": -1, "park": 4})
    return latest


@pytest.fixture(scope="module", name="local")
def _local() -> forecast.Run:
    """Makes two stores whose daily total increases by three sales."""
    dates = pd.date_range("2025-01-01", periods=12)
    days = np.arange(len(dates))
    sales = pd.DataFrame(
        {
            "unique_id": np.repeat(["harbor", "park"], len(days)),
            "ds": dates.append(dates),
            "y": np.concatenate((10 + 4 * days, 20 - days)),
            "available_at": dates.append(dates + pd.Timedelta(1, "D")),
        }
    )
    return forecast.run(
        sales,
        models={"swapped": _swapped},
        horizon=2,
        windows=4,
        step=1,
        select=False,
        ensemble=False,
        direction=True,
    )


def test_scores_total_direction_from_published_reference(local):
    """Two misses on the members can still predict their total's rise."""
    totals = forecast.aggregate(local, _GROUPS, level=0.5)
    assert local.leaderboard.direction_accuracy.item() == 0
    assert totals.leaderboard.direction_accuracy.item() == 1
    for frame in (totals.backtest, totals.future):
        # Park's prior-day sales arrive exactly at the origin, too late.
        day = (frame.origin - pd.Timestamp("2025-01-01")).dt.days
        assert (frame.reference == 30 + 3 * (day - 2)).all()
        assert (frame.prediction == frame.reference + 3).all()


def test_direction_is_optional_even_with_references(local):
    """Preserves reference data without enabling extra leaderboard metrics."""
    result = dataclasses.replace(
        local, leaderboard=local.leaderboard.drop(columns="direction_accuracy")
    )
    totals = forecast.aggregate(result, _GROUPS, level=None)
    assert "direction_accuracy" not in totals.leaderboard
    assert "reference" in totals.backtest
    assert "reference" in totals.future

    legacy = dataclasses.replace(
        result,
        backtest=result.backtest.drop(columns="reference"),
        future=result.future.drop(columns="reference"),
    )
    old = forecast.aggregate(legacy, _GROUPS, level=None)
    pd.testing.assert_frame_equal(old.leaderboard, totals.leaderboard)
    assert "reference" not in old.backtest
    assert "reference" not in old.future


def test_requires_both_reference_columns_for_direction(local):
    no_live = dataclasses.replace(
        local, future=local.future.drop(columns="reference")
    )
    no_refs = dataclasses.replace(
        no_live, backtest=local.backtest.drop(columns="reference")
    )
    for result in (no_live, no_refs):
        with pytest.raises(ValueError, match="reference"):
            forecast.aggregate(result, _GROUPS)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda rows: np.nan, "finite reference"),
        (lambda rows: rows.horizon, "Inconsistent reference"),
        (lambda rows: 1e308, "numeric range"),
    ],
)
@pytest.mark.parametrize("name", ["backtest", "future"])
def test_rejects_invalid_references(local, name, change, message):
    frame = getattr(local, name).assign(reference=change)
    result = dataclasses.replace(local, **{name: frame})
    with pytest.raises(ValueError, match=message):
        forecast.aggregate(result, _GROUPS, level=None)
