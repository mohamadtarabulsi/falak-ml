# SPDX-License-Identifier: SUL-1.0
"""Rows and series of a panel that a neural model trains on."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

torch = pytest.importorskip("torch")

_DAY = pd.Timedelta(1, "D")


def _panel(short=5, starts=(0, 3)):
    """Two long stores and a new one, all with the same last date."""
    dates = pd.date_range("2024-01-01", periods=20)
    parts = [
        pd.DataFrame(
            {
                "unique_id": key,
                "ds": dates[first:],
                "y": np.arange(first, 20) % 7 + level,
                "kind": kind,
            }
        )
        for key, first, level, kind in (
            ("a", starts[0], 1.0, "school"),
            ("b", starts[1], 5.0, "office"),
            ("new", 20 - short, 9.0, "club"),
        )
    ]
    return pd.concat(parts, ignore_index=True)


def _long(data):
    return data[data["unique_id"] != "new"]


def _recipe(**kwargs):
    settings = {"context": 4, "block_size": 2, "hidden_size": 4, "epochs": 1}
    return forecast.neural("gru", **(settings | kwargs))


@pytest.mark.parametrize("starts", [(0, 0), (0, 3)])
def test_a_late_release_ends_training_for_every_start(starts):
    """Equal and unequal starts both stop before the unpublished day."""
    data = _long(_panel(starts=starts)).drop(columns="kind")
    late = data["ds"].ge("2024-01-18") & data["unique_id"].eq("a")
    released = data["ds"].where(~late, data["ds"].max() + _DAY)
    model = _recipe().fit(data.assign(available_at=released))
    before = _recipe().fit(data[data["ds"] < "2024-01-18"])
    assert model.training == before.training
    pd.testing.assert_frame_equal(
        model.predict(data, horizon=2), before.predict(data, horizon=2)
    )
