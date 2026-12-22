# SPDX-License-Identifier: SUL-1.0
"""Check that pandas tables give the same forecasts as Polars tables."""

import datetime

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pl = pytest.importorskip("polars")

_START = datetime.datetime(2025, 1, 1)
_DAY = datetime.timedelta(days=1)


def _rows(size: int, future: int = 0) -> list[dict]:
    """Two series with text labels, a known promotion and a later plan."""
    return [
        {
            "unique_id": uid,
            "ds": _START + day * _DAY,
            "y": float((day * 5 + shift) % 11) if day < size else None,
            "promo": day % 3,
            "known_at": _START - _DAY,
            "store": store,
        }
        for uid, shift, store in (("007", 0, "east"), ("7", 4, "west"))
        for day in range(size + future)
    ]


def _frames(rows: list[dict]) -> tuple[pd.DataFrame, pl.DataFrame]:
    """The pandas copy is shuffled, zoned, categorical and half used."""
    frame = pd.DataFrame(rows)
    frame["ds"] = frame["ds"].dt.tz_localize("UTC").dt.tz_convert("Asia/Tokyo")
    frame["store"] = frame["store"].astype("category")
    frame["note"] = ["free text", 7] * (len(frame) // 2)
    return frame.sample(frac=1, random_state=3), pl.DataFrame(rows)


def _fit(data, more, plan):
    fitted = forecast.fit_polars(
        data, horizon=2, known=("promo",), strategy="recursive", scale=True
    )
    first = fitted.predict(plan[0])
    fitted.update(more)
    return [first, fitted.predict(plan[1]), fitted.checkpoint()]


def _categories(data, more, plan):
    del more, plan
    # Label encoding reads every column, so each needs a single type.
    names = ["unique_id", "ds", "y", "store"]
    options = {"static": ("store",), "categorical": ("store",), "horizon": 2}
    fitted = forecast.fit_categorical_polars(data[names], **options)
    return [fitted.predict()]


def _validate(data, more, plan):
    del more, plan
    options = {"horizon": 2, "windows": 2, "known": ("promo",)}
    return [forecast.polars_cv(data, **options)]


def _features(data, more, plan):
    del more, plan
    return [forecast.preprocess_polars(data, horizon=1, lags=(1, 2)).to_frame()]


@pytest.mark.parametrize("use", [_fit, _categories, _validate, _features])
def test_same_results(use):
    """Labels, zones, row order and unused columns do not matter."""
    rows = _rows(20, 4)
    history = _frames([row for row in rows if row["y"] is not None])
    arrival = _rows(21)
    arrival = _frames([row for row in arrival if row["ds"].day == 21])
    plans = [
        _frames([row for row in rows if first <= row["ds"].day <= first + 1])
        for first in (21, 22)
    ]
    ours, reference = (
        use(history[side], arrival[side], [plan[side] for plan in plans])
        for side in (0, 1)
    )
    assert len(ours) == len(reference)
    for actual, expected in zip(ours, reference):
        assert actual.equals(expected)


def test_missing_targets_mark_the_future():
    """Read NaN and NA in y as rows to forecast, not as observations."""
    rows = _rows(20, 2)
    frame, expected = _frames(rows)
    options = {"horizon": 2, "windows": 2, "known": ("promo",)}
    reference = forecast.polars_run(expected, **options).future
    for dtype in ("float64", "Float64", "Int64", object):
        data = frame.assign(y=frame["y"].astype(dtype))
        assert forecast.polars_run(data, **options).future.equals(reference)


def test_integer_dates_and_ids():
    """Keep integer steps and turn integer IDs into text as for Polars."""
    rows = {
        "unique_id": [10] * 9 + [9] * 9,
        "ds": [*range(9)] * 2,
        "y": [float(i * i % 7) for i in range(18)],
    }
    options = {"horizon": 2, "freq": 1, "lags": (1,)}
    expected = forecast.fit_polars(pl.DataFrame(rows), **options).predict()
    # An index that repeats a column is ignored.
    frame = pd.DataFrame(rows).set_index("ds", drop=False)
    actual = forecast.fit_polars(frame, **options).predict()
    assert actual.equals(expected)
    assert actual["unique_id"].to_list() == ["10", "10", "9", "9"]
    assert actual["ds"].to_list() == [9, 10, 9, 10]


def test_table_and_model_stay_apart():
    """Editing the table after it was prepared must not change the fit."""
    frame = pd.DataFrame({"ds": range(30), "y": np.arange(30.0) % 7})
    before = frame.copy()
    options = {"horizon": 3, "freq": 1, "lags": (1,)}
    prepared = forecast.preprocess_polars(frame, **options)
    pd.testing.assert_frame_equal(frame, before)
    frame["y"].to_numpy()[:] = np.arange(30.0) ** 2
    expected = forecast.fit_polars(before, **options).predict()
    assert prepared.fit().predict().equals(expected)


def test_labelled_model_stays_apart():
    """Editing the table must not change the history that a model keeps."""
    rows = pd.DataFrame({"ds": range(30), "y": np.arange(30.0) % 7, "s": "x"})
    options = {"static": ("s",), "categorical": ("s",), "freq": 1}
    results = []
    for level in (None, 1000.0):
        frame = rows[:-1].copy()
        fitted = forecast.fit_categorical_polars(
            frame, horizon=1, lags=(1, 2), **options
        )
        if level is not None:
            frame["y"].to_numpy()[:] = level
        results.append(fitted.update(rows[-1:]).predict())
    assert results[1].equals(results[0])


def test_nanoseconds_in_object_columns():
    """Timestamps from a database query keep their full precision."""
    stamps = pd.date_range("2025-01-01", periods=9) + pd.Timedelta(1, "ns")
    frame = pd.DataFrame({"ds": stamps, "y": np.arange(9.0)})
    result = forecast.fit_polars(
        frame.astype({"ds": object}), horizon=1, lags=(1,)
    ).predict()
    expected = pd.Timestamp("2025-01-10").value + 1
    assert result["ds"].cast(pl.Int64).to_list() == [expected]


def test_unreadable_tables():
    """Say which column is the problem and what to write instead."""
    data = pd.DataFrame(
        {
            "unique_id": ["a"] * 9,
            "ds": pd.date_range("2025-01-01", periods=9),
            "y": np.arange(9.0),
        }
    )
    mixed = data.assign(unique_id=["a"] * 5 + [2] * 4)
    cases = {
        r"index holds \['ds'\]. Pass data.reset_index": data.set_index("ds"),
        r"index holds \['ds', 'unique_id'\]": data.set_index(
            ["unique_id", "ds"]
        ),
        r"rename_axis\('ds'\).reset_index": data.set_index("ds").rename_axis(
            "date"
        ),
        r"data\['ds'\].dt.to_timestamp": data.assign(
            ds=data["ds"].dt.to_period("D")
        ),
        r"column unique_id .*astype\('string'\)": mixed,
        "distinct column names": pd.concat([data, data[["y"]]], axis=1),
        r"Missing columns \['y'\]": data[["unique_id", "ds"]],
        "nonempty": data.iloc[:0],
    }
    for message, frame in cases.items():
        with pytest.raises(ValueError, match=message):
            forecast.fit_polars(frame, horizon=1, lags=(1,))
    with pytest.raises(TypeError, match="Polars or pandas table"):
        forecast.fit_polars(data.to_numpy(), horizon=1)
