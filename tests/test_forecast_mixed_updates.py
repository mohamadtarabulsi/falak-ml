# SPDX-License-Identifier: SUL-1.0
"""Tests single-batch arrivals that extend old series and introduce new ones."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _sales(key, start=0, end=32):
    day = np.arange(start, end)
    dates = pd.Timestamp("2026-01-01") + pd.to_timedelta(day, unit="D")
    return pd.DataFrame(
        {
            "unique_id": key,
            "ds": dates,
            "y": key + day * 0.1 + np.cos(key * day),
            "available_at": dates,
            "floor_area": key * 10,
            "region": key % 2,
            "temperature": day + key,
        }
    )


def _fit(transform=True):
    recipe = forecast.regression(strategy="direct", lags=(1, 4), windows=(3,))
    if transform:
        recipe = forecast.transform(recipe, differences=(1, 7), scale=True)
    return forecast.fit_regression(
        pd.concat([_sales(1), _sales(2), _sales(3, 2)]),
        recipe,
        horizon=[1, 3],
        static=["floor_area"],
        categorical=["region"],
        past=["temperature"],
    )


@pytest.mark.parametrize("transform", [True, False])
def test_mixed_updates_match_independent_forecasts(transform):
    """Exercise new histories with distinct starts, ends and category codes."""
    model = _fit(transform)
    stream = forecast.incremental_regression(model)
    stream.update(_sales(3, 32, 34))
    batch = pd.concat(
        [
            _sales(3, 34, 35),
            _sales(1, 32, 36),
            _sales(4, 7, 32),
            _sales(5, 6, 36),
        ]
    )
    batch["unique_id"] = batch["unique_id"].astype("category")
    assert (
        stream.update(batch.sample(frac=1, random_state=1), allow_new=True)
        is stream
    )
    independent = [model.subset([i]) for i in (1, 2, 3)]
    independent[0].update(_sales(1, 32, 36))
    independent[2].update(_sales(3, 32, 35))
    independent.extend(
        [
            model.transfer(_sales(4, 7, 32)),
            model.transfer(_sales(5, 6, 36)),
        ]
    )
    expected = pd.concat([m.predict() for m in independent], ignore_index=True)
    pd.testing.assert_frame_equal(stream.predict(), expected)
    assert stream.origins == {
        str(i): m.origin for i, m in enumerate(independent, start=1)
    }
    stream.update(pd.concat([_sales(4, 32, 36), _sales(5, 36, 37)]))
    independent[3].update(_sales(4, 32, 36))
    independent[4].update(_sales(5, 36, 37))
    expected = pd.concat([m.predict() for m in independent], ignore_index=True)
    pd.testing.assert_frame_equal(stream.predict(), expected)


@pytest.mark.parametrize(
    "invalid, message",
    [
        (_sales(1, 33, 34), "consecutive"),
        (_sales(5, 3, 31), "cannot precede"),
        (_sales(5).assign(available_at="2026-02-02"), "available_at"),
        (_sales(2), "new series IDs"),
    ],
)
def test_mixed_update_rolls_back_all_ids(invalid, message):
    """Neither valid transfers nor valid updates survive a single failure."""
    stream = forecast.incremental_regression(_fit().subset([1, 3]))
    baseline = stream.predict()
    batch = pd.concat([_sales(3, 32, 37), _sales(4), invalid])
    with pytest.raises(ValueError, match=message):
        stream.update(batch, allow_new=True)
    pd.testing.assert_frame_equal(stream.predict(), baseline)
    stream.update(pd.concat([_sales(3, 32, 37), _sales(4)]), allow_new=True)
    assert set(stream.origins) == {"1", "3", "4"}


def test_new_series_requires_explicit_opt_in():
    model = _fit()
    stream = forecast.incremental_regression(model)
    with pytest.raises(TypeError, match="allow_new"):
        stream.update(_sales(4), allow_new="False")
    with pytest.raises(ValueError, match="Unknown series"):
        stream.update(pd.concat([_sales(1, 32, 35), _sales(4)]))
    pd.testing.assert_frame_equal(stream.predict(), model.predict())
    stream.update(_sales(4), allow_new=True)
    pd.testing.assert_frame_equal(
        stream.predict(ids=[4]), model.transfer(_sales(4)).predict()
    )
