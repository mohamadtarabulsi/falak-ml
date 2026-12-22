# SPDX-License-Identifier: SUL-1.0
"""Parity, input validation and leak checks for Polars expressions."""

import datetime

import numpy as np
import pandas as pd
import pytest

from falak_ml.forecast import columnar, lags

pl = pytest.importorskip("polars")
pytest.importorskip("pyarrow")


def _panel(delay=False):
    """Produce a scrambled panel with a common nullable suffix."""
    size = 32
    random = np.random.default_rng(59)
    data = pd.DataFrame(
        {
            "unique_id": [3, 21, 2] * size,
            "ds": pd.date_range("2023-01-01", periods=size).repeat(3),
            "y": random.normal(size=3 * size),
        }
    )
    if delay:
        delays = random.choice([0, 0, 0, 1, 2, 6], len(data))
        data["available_at"] = data.ds + pd.to_timedelta(delays, unit="D")
        data.loc[data.index[-6:], "available_at"] = pd.NaT
    data.loc[data.index[-6:], "y"] = np.nan
    return data.sample(frac=1, random_state=103)


@pytest.mark.parametrize("delay", [True, False])
@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"rolling": (2, 5, 9), "ewm": 0.3, "expanding": True},
        {"rolling": (7,), "seasonal": ((3, 2),), "offset": 2},
        {"seasonal": ((4, 3),), "origin": "2023-01-17T00:00Z"},
        {
            "expanding": True,
            "rolling": (2, 7),
            "seasonal": ((7, 2), (2, 4)),
            "statistics": ("mean", "sum", "max", "min", "std"),
            "quantiles": (0.2, 0.5, 0.7),
            "offset": 2,
            "ewm": 0.5,
        },
        {
            "lags": (1, 10**19),
            "rolling": (10**19,),
            "seasonal": ((7, 4),),
            "expanding": True,
            "ewm": 0.7,
            "origin": "2023-01-01",
        },
    ],
)
def test_matches_pandas_through_origin(delay, kwargs):
    """Verify every row, including all nulls, names and UTC dates."""
    data = _panel(delay)
    table = pl.from_pandas(data)
    scan = table.lazy().with_columns(extra=pl.lit("discard"))
    result = columnar.polars_features(scan, **kwargs)
    assert result.equals(columnar.polars_features(table, **kwargs))
    assert result.schema["ds"] == pl.Datetime("ns")
    assert not result.select(pl.col(pl.Float64).is_nan().any()).to_numpy().any()
    pd.testing.assert_frame_equal(
        result.to_pandas(),
        lags.lag_features(data, **kwargs),
        rtol=1e-9,
        atol=1e-11,
    )


def test_typed_dates_and_non_string_ids():
    """Sort string keys after normalizing date and categorical types."""
    data = pl.DataFrame(
        {
            "unique_id": ["z", "x", "z", "x"],
            "ds": [datetime.date(2025, m, 1) for m in (2, 2, 1, 1)],
            "y": [2, 20, 1, 10],
        }
    ).with_columns(pl.col("unique_id").cast(pl.Categorical))
    output = columnar.polars_features(data, freq="MS")
    assert output["unique_id"].to_list() == ["x"] * 3 + ["z"] * 3
    assert output["lag1"].to_list() == [None, 10, 20, None, 1, 2]


def test_strict_release_boundary_and_time_zones():
    """A release exactly at issuance belongs to a later feature row."""
    data = pl.DataFrame(
        {
            "ds": [0, 10, 20, 30],
            "available_at": [9, 20, 29, None],
            "y": [7, 8, 9, None],
        }
    ).with_columns(
        pl.col("ds", "available_at").cast(pl.Datetime("ns", "Asia/Tokyo"))
    )
    result = columnar.polars_features(data, freq="10ns", rolling=(2,))
    assert result["ds"].cast(pl.Int64).to_list() == [0, 10, 20, 30]
    assert result["lag1"].to_list() == [None, 7, None, 9]
    assert result["rolling_mean_2"].to_list() == [None, None, None, 8.5]


def test_no_roundoff_channel_from_unavailable_observations():
    """A pending extreme label cannot alter later eligible rolling results."""
    dates = pd.date_range("2025-01-01", periods=20)
    data = pl.DataFrame({"ds": dates, "y": np.arange(20, dtype=float)})
    data = data.with_columns(
        available_at=pl.when(pl.col("y") == 0)
        .then(dates[15])
        .otherwise(pl.col("ds"))
    )
    poison = data.with_columns(
        y=pl.when((pl.col("y") == 0) | (pl.col("y") >= 15))
        .then(1e16)
        .otherwise(pl.col("y"))
    )
    args = dict(rolling=(3,), seasonal=((3, 4),), expanding=True, ewm=0.3)
    expected = columnar.polars_features(data, origin=dates[15], **args)
    actual = columnar.polars_features(poison, **args).head(16)
    assert expected.equals(actual)
    assert actual["seasonal_mean_3_4"][-1] == 7.5
    assert actual["expanding_mean"].null_count() == 16


@pytest.mark.parametrize(
    "fields",
    [
        {"ds": [1, 2]},
        {"ds": ["2025-01-01", None]},
        {"ds": ["2025-01-01", "2025-01-01"]},
        {"ds": ["2025-01-01", "2025-01-03"]},
        {"y": [np.inf, 2]},
        {"y": [True, False]},
        {"y": [2**53 + 1, 4]},
        {"y": [None, 2]},
        {"available_at": ["2025-01-01", "2025-01-01"]},
        {"unique_id": ["a", "b"]},
        {"unique_id": ["a", " "]},
        {"unique_id": [None, 1]},
        {"unique_id": [True, False]},
    ],
)
def test_reject_malformed_panels(fields):
    """Refuse invalid calendars, publications, series and numbers."""
    data = {"ds": ["2025-01-01", "2025-01-02"], "y": [1, 2]}
    data.update(fields)
    with pytest.raises(ValueError):
        columnar.polars_features(pl.DataFrame(data))


def test_reject_overflow_and_invalid_inputs():
    """Avoid returning infinities or silently converting arbitrary sources."""
    with pytest.raises(TypeError, match="Polars"):
        columnar.polars_features(_panel())
    with pytest.raises(ValueError, match="ds"):
        columnar.polars_features(pl.DataFrame({"y": [1]}))
    frame = pl.DataFrame(
        {"ds": ["2024-01-01", "2024-01-02"], "y": [1e200, -1e200]}
    )
    with pytest.raises(ValueError, match="nonempty"):
        columnar.polars_features(frame.head(0))
    with pytest.raises(ValueError, match="rescale"):
        columnar.polars_features(frame, rolling=(2,))
