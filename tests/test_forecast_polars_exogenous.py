# SPDX-License-Identifier: SUL-1.0
"""Feature and publication parity on columnar exogenous panels."""

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import transform_exog_polars

pl = pytest.importorskip("polars")


@pytest.mark.parametrize("late", [False, True])
@pytest.mark.parametrize("alpha", [0.25, 1])
def test_pandas_parity(late, alpha):
    """Match every window, lead, source and nanosecond release."""
    rng = np.random.default_rng(100)
    dates = np.tile(
        pd.date_range("2024-02-28", periods=19, freq="6h").to_numpy(), 3
    )
    releases = dates + np.timedelta64(1, "ns")
    if late:
        releases[2] = releases[13] + np.timedelta64(1, "ns")
    frame = pl.DataFrame(
        {
            "unique_id": np.repeat(["x", "a", "b"], 19),
            "ds": dates,
            "price": rng.normal(size=57),
            "rain": rng.integers(1, 50, size=57),
            "known_at": dates - np.timedelta64(6, "h"),
            "rain_known_at": releases,
        }
    ).sample(fraction=1, shuffle=True, seed=12)
    options = dict(
        lags=(2, 3, 30),
        offset=2,
        rolling=(2, 5),
        seasonal=((3, 4),),
        statistics=("mean", "std", "min", "max", "sum"),
        expanding=True,
        ewm=alpha,
        quantiles=(0.2, 0.8),
        horizon=2,
        freq="6h",
    )
    result = transform_exog_polars(frame.lazy(), **options)
    expected = forecast.transform_exog(
        pd.DataFrame({name: frame[name].to_numpy() for name in frame.columns}),
        **options,
    )
    assert result.columns == list(expected)
    for name in result.columns:
        actual = result[name].to_numpy()
        if name in ("unique_id", "ds") or name.endswith("known_at"):
            np.testing.assert_array_equal(actual, expected[name].to_numpy())
        else:
            np.testing.assert_allclose(actual, expected[name], atol=1e-10)


def test_late_value_cannot_taint_subsequent_windows():
    """An unpublished outlier cannot change even the rounding of later rows."""
    frame = pl.DataFrame(
        dict(
            ds=range(6),
            x=[1e25, 1.2, 2.1, 1.7, 6.4, 3.1],
            known_at=[9, 1, 2, 3, 4, 5],
        )
    )
    result = transform_exog_polars(frame, (), freq=1, rolling=(2,), horizon=1)
    assert result["known_at"].to_list() == [None, None, 9, 2, 3, 4, 5]
    np.testing.assert_allclose(
        result["x_rolling_std_2"][3:].to_numpy(),
        np.abs(np.diff(frame["x"].to_numpy()[1:])) / np.sqrt(2),
    )


def test_seasonal_stride_and_empty_windows():
    """The phase determines the newest contributor to a seasonal statistic."""
    start = 2**62
    frame = pl.DataFrame(
        dict(ds=range(5), x=range(5), known_at=[start + i for i in range(5)])
    )
    result = transform_exog_polars(
        frame, (), freq=1, seasonal=((3, 2),), horizon=3
    )
    assert result["x_seasonal_mean_3_2"].to_list() == [None] * 6 + [1.5, 2.5]
    assert result["known_at"].to_list() == [None] * 6 + [start + 3, start + 4]
    short = transform_exog_polars(frame, (), freq=1, rolling=(30,))
    assert short["known_at"].null_count() == 5


@pytest.mark.parametrize("suffix", ["csv", "parquet"])
def test_file_to_direct_forecast(tmp_path, suffix):
    """Use a generated lag as a known feature and enforce the issue cutoff."""
    source = tmp_path / f"prices.{suffix}"
    rows = pl.DataFrame(dict(ds=range(50), price=range(20, 70)))
    if suffix == "csv":
        rows.write_csv(source)
    else:
        rows.write_parquet(source)
    features = transform_exog_polars(source, (2,), freq=1, horizon=2)
    assert features["unique_id"].unique().to_list() == ["series"]
    history = (
        features.drop_nulls().head(48).with_columns(y=pl.col("price_lag2") * 2)
    )
    fitted = forecast.fit_polars(
        history, known=["price_lag2"], freq=1, horizon=2, lags=[1, 2]
    )
    future = features.tail(2)
    assert fitted.predict(future)["ds"].to_list() == [50, 51]
    with pytest.raises(ValueError, match="known|release"):
        fitted.predict(future.with_columns(known_at=50))


@pytest.mark.parametrize(
    "extra",
    [
        {"ds": [1, 1]},
        {"ds": [1, 3]},
        {"ds": [1, None]},
        {"x": [1.0, np.inf]},
        {"x": [None, 1]},
        {"x": ["abc", "def"]},
        {"w_known_at": [2, 3]},
        {"available_at": [1, 2]},
        {"y": [4, 5]},
        {"unique_id": [1, 2]},
        {"known_at": [1, None]},
    ],
)
def test_bad_data(extra):
    """Reject misaligned series, targets, missing and invalid releases."""
    with pytest.raises(ValueError):
        transform_exog_polars(
            pl.DataFrame(dict(ds=[1, 2], x=[4, 8]) | extra), freq=1
        )


def test_bad_schema_and_extension():
    """Check all fields and extension bounds before returning predictions."""
    with pytest.raises(ValueError, match="Missing ds"):
        transform_exog_polars(pl.DataFrame({"x": [1]}))
    with pytest.raises(ValueError, match="covariate"):
        transform_exog_polars(pl.DataFrame({"ds": [1]}))
    with pytest.raises(ValueError, match="shortest"):
        transform_exog_polars(
            pl.DataFrame(dict(ds=[1, 2], x=[4, 8])),
            (2,),
            rolling=(2,),
            freq=1,
            horizon=2,
        )
