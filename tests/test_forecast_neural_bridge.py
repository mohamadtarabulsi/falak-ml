# SPDX-License-Identifier: SUL-1.0
"""Forecasts that start at the last date of each series."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pytest.importorskip("torch")


def _history():
    """Two stores, the second without the last five days."""
    dates = pd.date_range("2024-01-01", periods=30)
    return pd.DataFrame(
        {
            "unique_id": ["a"] * 30 + ["b"] * 25,
            "ds": [*dates, *dates[:-5]],
            "y": np.arange(55) % 7 + 2.0,
        }
    )


def _recipe(**kwargs):
    return forecast.neural("gru", context=6, block_size=3, epochs=1, **kwargs)


def test_each_series_starts_after_its_own_last_date():
    """The early store gets the forecast that it would get on its own."""
    data = _history()
    # Trained on early dates only, so that b can also be forecast alone.
    model = _recipe().fit(data[data["ds"] < "2024-01-20"])
    full = model.predict(data, horizon=2, bridge=True)
    assert full.groupby("unique_id").size().to_dict() == {"a": 2, "b": 7}
    assert full.groupby("unique_id")["ds"].min().dt.day.to_dict() == {
        "a": 31,
        "b": 26,
    }
    alone = model.predict(data[data["unique_id"] == "b"], horizon=7)
    pd.testing.assert_frame_equal(
        full[full["unique_id"] == "b"].reset_index(drop=True), alone
    )
    shared = full[full["ds"] >= "2024-01-31"].reset_index(drop=True)
    pd.testing.assert_frame_equal(shared, model.predict(data, horizon=2))


def test_quantiles_parameters_and_paths_include_the_bridge():
    """Every kind of forecast lists the same dates."""
    data = _history()
    model = _recipe(likelihood="quantile").fit(data)
    expected = model.predict(data, horizon=2, bridge=True)[["unique_id", "ds"]]
    tables = [
        model.predict_quantiles(data, horizon=2, bridge=True),
        model.predict_samples(data, horizon=2, num_samples=3, bridge=True),
    ]
    model = _recipe(likelihood="gaussian").fit(data)
    tables.append(model.predict_parameters(data, horizon=2, bridge=True))
    for table in tables:
        dates = table[["unique_id", "ds"]].drop_duplicates(ignore_index=True)
        pd.testing.assert_frame_equal(dates, expected)
    paths = tables[1]
    assert paths.groupby("sample").size().tolist() == [len(expected)] * 3


def test_an_early_store_on_its_own_is_explained():
    """The message says which dates disagree and what to pass."""
    data = _history()
    model = _recipe().fit(data)
    message = "from 2024-01-26.* up to 2024-01-30 23.* every series"
    with pytest.raises(ValueError, match=message):
        model.predict(data[data["unique_id"] == "b"], horizon=2)
