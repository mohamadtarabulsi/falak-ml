# SPDX-License-Identifier: SUL-1.0
"""Exercise publication boundaries on direct calls to catalog models."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _window(zone=None):
    """Splits a shuffled two-series window with one unscored bridge day."""
    dates = pd.date_range("2024-02-01", periods=25, tz=zone)
    data = pd.DataFrame(
        {
            "unique_id": np.repeat(["a", "b"], len(dates)),
            "ds": dates.append(dates),
            "y": np.arange(50),
            "promo": np.arange(50) % 3,
        }
    ).sample(frac=1, random_state=8)
    history = data.loc[data.ds < dates[-3]].copy()
    future = data.loc[data.ds >= dates[-3]].drop(columns="y")
    history.attrs["forecast_releases"] = tuple(
        history.ds + pd.Timedelta(1, "D")
    )
    history.attrs["forecast_known_at"] = tuple(history.ds)
    future.attrs["forecast_origin"] = dates[-2]
    future.attrs["forecast_known_at"] = (dates[-3],) * len(future)
    return history, future


@pytest.mark.parametrize(
    "name",
    [
        "arima",
        "drift",
        "ets",
        "kalman",
        "kernel_npts",
        "npts",
        "rolling_drift",
        "sarimax",
        "varima",
    ],
)
@pytest.mark.parametrize("issue", ["early", "late"])
def test_invalid_target_blocks_fit(name, issue):
    history, future = _window()
    releases = list(history.attrs["forecast_releases"])
    releases[2] = (
        future.attrs["forecast_origin"]
        if issue == "late"
        else history.ds.iloc[2] - pd.Timedelta(1, "ns")
    )
    history.attrs["forecast_releases"] = tuple(releases)
    with pytest.raises(ValueError, match="forecast_releases"):
        forecast.model(name)(history, future, freq="D")


@pytest.mark.parametrize("name", ["arima", "kernel_npts", "sarimax", "varima"])
@pytest.mark.parametrize("partition", ["history", "future"])
def test_known_time_checked_in_both_partitions(name, partition):
    history, future = _window()
    frame = history if partition == "history" else future
    known = list(frame.attrs["forecast_known_at"])
    known[3] = future.attrs["forecast_origin"]
    frame.attrs["forecast_known_at"] = tuple(known)
    options = {"covariates": True} if name == "sarimax" else {}
    with pytest.raises(ValueError, match="forecast_known_at"):
        forecast.model(name, **options)(history, future, freq="D")


def test_ignored_metadata_cannot_change_target_only_forecast():
    history, future = _window()
    model = forecast.model("drift")
    expected = model(history, future, freq="D")
    for frame in (history, future):
        frame.attrs["forecast_known_at"] = (future.ds.max(),) * len(frame)
        frame["promo"] *= 100
    pd.testing.assert_frame_equal(model(history, future, freq="D"), expected)


@pytest.mark.parametrize("zone", [None, "America/New_York"])
def test_bridge_day_is_available_to_regressor(zone):
    history, future = _window(zone)
    model = forecast.model("arima", order=(0, 0, 0), constant=True)
    expected = model(history, future, freq="D")
    assert np.isfinite(expected.prediction).all()
    assert len(expected) == len(future)
    future.attrs.pop("forecast_origin")
    with pytest.raises(ValueError, match="forecast_releases"):
        model(history, future, freq="D")


def test_known_times_require_one_stamp_per_row():
    history, future = _window()
    future.attrs["forecast_known_at"] = tuple(history.ds)
    with pytest.raises(ValueError, match="misaligned forecast_known_at"):
        forecast.model("arima")(history, future, freq="D")


def test_local_model_slices_metadata_by_position():
    history, future = _window()
    history.attrs["forecast_releases"] = history.ds + pd.Timedelta(1, "D")
    future.attrs["forecast_releases"] = tuple(future.ds)
    model = forecast.local_fallback(forecast.model("drift"))
    with pytest.raises(ValueError, match="Input releases"):
        model(history, future, freq="D")
    future.attrs["forecast_releases"] = future.attrs["forecast_known_at"]
    actual = model(history, future, freq="D")
    assert np.isfinite(actual.prediction).all()
    assert len(actual) == len(future)
