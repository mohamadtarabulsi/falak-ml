# SPDX-License-Identifier: SUL-1.0
"""Checks forecast routing at the pooled and differenced history boundaries."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast.short_items import forecast_with_short_items


def _items(*counts):
    def history(item, count):
        return pd.DataFrame(
            {
                "unique_id": item,
                "ds": pd.date_range(end="2024-03-31", periods=count),
                "y": item * 100.0 + np.arange(count),
            }
        )

    combined = pd.concat([history(index, n) for index, n in enumerate(counts)])
    return combined.sample(frac=1, random_state=4)


def _model(strategy="direct"):
    estimator = forecast.regression(
        lags=[1, 3], windows=(), ewm=(), strategy=strategy, calendar=False
    )
    return forecast.transform(estimator, differences=[7, 1])


@pytest.mark.parametrize("strategy", ["recursive", "direct", "stacked"])
def test_exact_width_and_fallback(strategy):
    """Eight lost differences plus three lags need eleven input dates."""
    frame = _items(1, 7, 10, 11, 40)
    original = frame.copy()
    actual = forecast_with_short_items(
        frame, _model(strategy), season=7, horizon=9
    )
    pd.testing.assert_frame_equal(frame, original)
    assert actual.groupby("unique_id").size().tolist() == [9] * 5
    assert actual.groupby("unique_id")["route"].first().tolist() == [
        "naive",
        "seasonal_naive",
        "seasonal_naive",
        "regression",
        "regression",
    ]
    assert actual["prediction"].tolist()[:27] == (
        [0] * 9
        + list(range(100, 107))
        + [100, 101]
        + list(range(203, 210))
        + [203, 204]
    )
    fit = forecast.fit_regression(
        frame[frame["unique_id"] >= 3],
        _model(strategy),
        horizon=9,
    )
    pd.testing.assert_frame_equal(
        actual.iloc[27:].reset_index(drop=True).drop(columns="route"),
        fit.predict(),
    )


def _known(frame):
    return frame.assign(
        promo=frame["ds"].dt.day % 2,
        known_at=pd.Timestamp("2023-01-01"),
    )


def _grid():
    return _known(
        pd.DataFrame(
            {
                "unique_id": [0, 0, 1, 1],
                "ds": list(pd.date_range("2024-04-01", periods=2)) * 2,
            }
        )
    )


def test_future_and_roles():
    """Drop fallback-only categories from the fitted design."""
    frame = _known(_items(1, 24))
    frame["store"] = "id" + frame.unique_id.astype(str)
    frame["floor"] = frame.unique_id + 3.0
    frame["stock"] = frame.y * 2
    future = _grid()
    roles = dict(
        known=["promo"], categorical=["store"], static=["floor"], past=["stock"]
    )
    actual = forecast_with_short_items(
        frame, _model(), horizon=2, future=future, **roles
    )
    expected = forecast.fit_regression(
        frame[frame.unique_id == 1], _model(), horizon=2, **roles
    ).predict(future=future.iloc[2:])
    pd.testing.assert_frame_equal(
        actual.iloc[2:].drop(columns="route").reset_index(drop=True),
        expected,
    )


def test_all_baselines_or_pooled():
    """A direct fit needs an example for the longest requested lead."""
    frame = _items(11, 12)
    direct = forecast_with_short_items(frame, _model(), horizon=2)
    assert direct["route"].tolist() == ["naive"] * 4
    assert direct["prediction"].tolist() == [10, 10, 111, 111]
    recursive = forecast_with_short_items(frame, _model("recursive"), horizon=2)
    assert recursive["route"].tolist() == ["regression"] * 4
    one = forecast_with_short_items(
        _items(15).drop(columns="unique_id"),
        forecast.regression(),
        horizon=2,
    )
    assert one.unique_id.tolist() == ["series"] * 2


def test_late_releases_in_baselines():
    """Short items are checked even when every item uses the baseline."""
    frame = _known(_items(1, 4)).reset_index(drop=True)
    args = dict(model=_model(), horizon=2, known=["promo"])
    with pytest.raises(ValueError, match="future"):
        forecast_with_short_items(frame, **args)
    with pytest.raises(ValueError, match="future"):
        forecast_with_short_items(frame, future=_grid().iloc[1:], **args)
    future = _grid()
    future.loc[0, "known_at"] = pd.Timestamp("2024-04-01")
    with pytest.raises(ValueError, match="known_at"):
        forecast_with_short_items(frame, future=future, **args)
    frame["available_at"] = frame.ds
    frame.loc[frame.unique_id == 0, "available_at"] = pd.Timestamp("2024-04-01")
    with pytest.raises(ValueError, match="available_at"):
        forecast_with_short_items(frame, future=_grid(), **args)


def test_invalid_inputs():
    """An impossible specification must not silently become a baseline."""
    frame = _items(2)
    with pytest.raises(ValueError, match="season"):
        forecast_with_short_items(frame, _model(), horizon=1, season=False)
    with pytest.raises(ValueError, match="horizon"):
        forecast_with_short_items(frame, _model(), horizon=0)
    with pytest.raises(TypeError, match="regression"):
        forecast_with_short_items(frame, object(), horizon=1)
    with pytest.raises(ValueError, match="fixed differences"):
        model = forecast.transform(forecast.regression(), differences="auto")
        forecast_with_short_items(frame, model, horizon=2)
    with pytest.raises(ValueError, match="past features"):
        forecast_with_short_items(
            frame, _model("recursive"), horizon=2, past=["units"]
        )
