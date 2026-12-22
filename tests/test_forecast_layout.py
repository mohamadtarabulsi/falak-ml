# SPDX-License-Identifier: SUL-1.0
"""Checks series boundaries with mixed history lengths and input dtypes."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _history():
    """Builds two length groups with labels that sort differently as text."""
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "unique_id": key,
                    "ds": pd.date_range(end="2024-02-29", periods=count),
                    "y": key * np.arange(count, dtype=float) ** 2,
                    "scale": key + 1,
                }
            )
            for key, count in ((2, 18), (13, 14), (8, 18), (10, 14))
        ],
        ignore_index=True,
    )


def _fit(data, strategy="direct"):
    model = forecast.regression(lags=(1, 3), strategy=strategy)
    return forecast.fit_regression(
        data, model, horizon=3, static=["scale"]
    ).predict()


@pytest.mark.parametrize("strategy", ["direct", "recursive", "stacked"])
@pytest.mark.parametrize("dtype", ["Int64", "category", "string", str, object])
def test_shuffled_ids_preserve_labels_anchors_and_predictions(strategy, dtype):
    data = _history()
    ordered = data.assign(unique_id=data["unique_id"].astype(str)).sort_values(
        ["unique_id", "ds"]
    )
    expected = _fit(ordered, strategy)
    assert list(expected["unique_id"].unique()) == ["10", "13", "2", "8"]
    mixed = data.sample(frac=1, random_state=35)
    mixed["unique_id"] = mixed["unique_id"].astype(dtype)
    mixed.index = np.arange(len(mixed)) % 5
    original = mixed.copy()
    pd.testing.assert_frame_equal(_fit(mixed, strategy), expected)
    pd.testing.assert_frame_equal(mixed, original)


@pytest.mark.parametrize("dtype", ["Int64", "category", "string", object])
def test_reject_missing_key_before_grouping(dtype):
    data = _history()
    data["unique_id"] = data["unique_id"].astype(dtype)
    data.loc[8, "unique_id"] = pd.NA
    with pytest.raises(ValueError, match="unique_id"):
        _fit(data)


def test_reject_text_integer_id_collision():
    data = _history()
    data["unique_id"] = data["unique_id"].astype(object)
    data.loc[8, "unique_id"] = "2"
    with pytest.raises(ValueError, match="unique_id"):
        _fit(data)
