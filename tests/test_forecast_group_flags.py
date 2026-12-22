# SPDX-License-Identifier: SUL-1.0
"""Check lags of groups that a true or false column defines."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import lag_transforms as lt

pl = pytest.importorskip("polars")

_GROUPS = [
    forecast.LagGroup({1: [lt.RollingMean(3)]}, groupby=["online"]),
    forecast.LagGroup({1: [lt.Lag(1)]}),
]


def _shops():
    rng = np.random.default_rng(3)
    dates = pd.date_range("2025-01-01", periods=25)
    parts = [
        pd.DataFrame(
            {
                "unique_id": f"shop{number}",
                "ds": dates,
                "online": number % 3 == 0,
                "y": rng.normal(size=25) + 4 * number,
            }
        )
        for number in range(5)
    ]
    return pd.concat(parts, ignore_index=True)


def test_a_flag_groups_like_a_word():
    data = _shops()
    words = data.assign(online=np.where(data["online"], "web", "store"))
    actual, expected = (
        forecast.lag_features(table, lags=(), groups=_GROUPS)
        for table in (data, words)
    )
    pd.testing.assert_frame_equal(actual, expected)


def test_a_saved_model_keeps_the_flag(tmp_path):
    data = _shops()
    fitted, coded = (
        forecast.fit_grouped_regression(
            table, groups=_GROUPS, horizon=3, strategy="recursive"
        )
        for table in (data, data.assign(online=data["online"].astype(int)))
    )
    expected = coded.predict()
    pd.testing.assert_frame_equal(fitted.predict(), expected)
    fitted.save(tmp_path / "shops.falak")
    loaded = type(fitted).load(tmp_path / "shops.falak")
    pd.testing.assert_frame_equal(loaded.predict(), expected)


def test_a_polars_flag_groups_like_a_number(tmp_path):
    flags = pl.from_pandas(_shops())
    numbers = flags.with_columns(pl.col("online").cast(pl.Int64))
    fitted, coded = (
        forecast.fit_polars(
            table,
            horizon=3,
            strategy="recursive",
            lags=(1,),
            group_lag_transforms={1: [lt.RollingMean(3)]},
            groupby=["online"],
        )
        for table in (flags, numbers)
    )
    expected = coded.predict()
    assert fitted.predict().equals(expected)
    fitted.save(tmp_path / "shops.falak")
    assert (
        type(fitted).load(tmp_path / "shops.falak").predict().equals(expected)
    )


@pytest.mark.parametrize("missing", [None, 0.5])
def test_a_flag_must_be_complete(missing):
    data = _shops().astype({"online": object})
    data.loc[7, "online"] = missing
    with pytest.raises(ValueError, match="online needs complete string"):
        forecast.lag_features(data, lags=(), groups=_GROUPS)
