# SPDX-License-Identifier: SUL-1.0
"""Checks actual and simulated release cutoffs on direct model calls."""

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast.demand import demand_model
from falak_ml.forecast.regression import regression


def _frames(*, unequal=False, zone=None):
    dates = pd.date_range("2024-01-01", periods=45, tz=zone)
    rows = pd.DataFrame(
        {"ds": dates, "promo": np.arange(45) % 2, "y": np.arange(45)}
    )
    data = pd.concat(
        [
            rows.assign(unique_id="a"),
            rows.iloc[5 if unequal else 0 :].assign(unique_id="b"),
        ],
        ignore_index=True,
    )
    history = data.loc[data.ds < dates[-3]].copy()
    future = data.loc[data.ds >= dates[-3]].drop(columns="y")
    if unequal:
        history.attrs["forecast_unequal_starts"] = True
    return history, future


@pytest.mark.parametrize("unequal", [False, True])
@pytest.mark.parametrize("delay", [0, 1])
@pytest.mark.parametrize(
    ("target", "key"),
    [
        ("history", "forecast_releases"),
        ("history", "forecast_known_at"),
        ("future", "forecast_known_at"),
    ],
)
def test_actual_cutoff_rejects_one_unpublished_row(unequal, delay, target, key):
    history, future = _frames(unequal=unequal)
    frame = history if target == "history" else future
    stamps = (
        frame.ds
        if key == "forecast_releases"
        else frame.ds - pd.Timedelta(10, "D")
    )
    stamps = list(stamps)
    stamps[-1] = future.ds.min() + pd.Timedelta(delay, "D")
    frame.attrs[key] = tuple(stamps)
    with pytest.raises(ValueError, match=key):
        regression()(history, future, freq="D")


@pytest.mark.parametrize("unequal", [False, True])
def test_declared_delay_matches_timely_training(unequal):
    history, future = _frames(unequal=unequal)
    model = regression(strategy="direct")
    expected = model(history, future, freq="D")
    history.attrs["forecast_releases"] = tuple(
        history.ds + pd.Timedelta(1, "D")
    )
    for frame in (history, future):
        frame.attrs["forecast_known_at"] = tuple(
            frame.ds - pd.Timedelta(4, "D")
        )
    future.attrs["forecast_origin"] = future.ds.iloc[1]
    pd.testing.assert_frame_equal(model(history, future, freq="D"), expected)


def test_unsorted_rows_and_time_zones():
    history, future = _frames(zone="America/New_York")
    model = regression()
    expected = model(history, future, freq="D")
    history = history.iloc[::-1]
    history.attrs["forecast_releases"] = tuple(
        history.ds.dt.tz_convert("UTC").astype(str)
    )
    pd.testing.assert_frame_equal(model(history, future, freq="D"), expected)


def test_malformed_publication_information():
    history, future = _frames()
    model = regression()
    history.attrs["forecast_releases"] = (history.ds.min(),)
    with pytest.raises(ValueError, match="per row"):
        model(history, future, freq="D")
    history.attrs["forecast_releases"] = tuple(
        history.ds - pd.Timedelta(1, "D")
    )
    with pytest.raises(ValueError, match="ds <="):
        model(history, future, freq="D")
    history.attrs["forecast_releases"] = (pd.NaT,) * len(history)
    with pytest.raises(ValueError, match="complete ISO"):
        model(history, future, freq="D")


@pytest.mark.parametrize("origin", [pd.Timestamp("2099-01-01"), [1], None])
def test_cannot_postpone_origin_beyond_prediction_grid(origin):
    history, future = _frames()
    future.attrs["forecast_origin"] = origin
    with pytest.raises(ValueError, match="future grid"):
        regression()(history, future, freq="D")


def test_demand_uses_targets_only():
    history, future = _frames()
    model = demand_model()
    expected = model(history, future, freq="D")
    for frame in (history, future):
        frame.attrs["forecast_known_at"] = (future.ds.max(),) * len(frame)
    pd.testing.assert_frame_equal(model(history, future, freq="D"), expected)
    history.attrs["forecast_releases"] = tuple(
        history.ds + pd.Timedelta(1, "D")
    )
    with pytest.raises(ValueError, match="forecast_releases"):
        model(history, future, freq="D")
