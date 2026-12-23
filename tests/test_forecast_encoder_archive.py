# SPDX-License-Identifier: SUL-1.0
"""Check calendar state and forecasts after reloading a fitted encoder."""

import json

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast


def _calendar():
    """Give one store a day-of-week effect and a long-term trend."""
    dates = pd.date_range("2025-01-01", periods=90)
    return pd.DataFrame(
        {
            "unique_id": "north",
            "ds": dates,
            "y": 25 + 9 * (dates.day_of_week < 5) + np.arange(90) / 4,
        }
    )


def test_stored_regression_uses_frozen_fields_after_restart(tmp_path):
    """No history or fit is needed to reconstruct the future schedule."""
    data = _calendar()
    encoder = forecast.SequentialEncoder(
        cyclic=("dayofweek",), calendar=("month",), position=True
    ).fit(data.head(28))
    history = encoder.transform(data.iloc[28:])
    trained = forecast.fit_regression(
        history,
        forecast.regression(strategy="direct", calendar=False),
        known=encoder.columns,
        horizon=7,
    )
    future = encoder.future(trained.make_future_dataframe())
    expected = trained.predict(future=future)
    encoder.save(tmp_path / "time.json")
    forecast.save_regression(trained, tmp_path / "model.fv")
    restored = forecast.FittedEncoder.load(tmp_path / "time.json")
    model = forecast.load_regression(tmp_path / "model.fv")
    assert encoder == restored
    actual = restored.future(model.make_future_dataframe())
    pd.testing.assert_frame_equal(actual, future, check_exact=True)
    pd.testing.assert_frame_equal(
        model.predict(future=actual), expected, check_exact=True
    )
    late = actual.assign(known_at=model.origin)
    with pytest.raises(ValueError, match="known|release|available"):
        model.predict(future=late)


def test_validation_cutoff_and_partial_releases_survive(tmp_path):
    """Hold back validation and retain exact nanoseconds across the archive."""
    data = _calendar()
    data["available_at"] = data["ds"] + pd.Timedelta(123456789, unit="ns")
    fitted = forecast.SequentialEncoder(position=True).fit(
        data, block_size=7, validation_windows=2
    )
    path = str(tmp_path / "future.json")
    fitted.save(path)
    record = json.loads((tmp_path / "future.json").read_text("utf-8"))
    assert record["known_at_ns"] == data.available_at.iloc[75].value
    assert record["anchor_ns"] == data.ds.iloc[75].value
    assert set(record).isdisjoint({"y", "history", "ds", "unique_id"})
    restored = forecast.FittedEncoder.load(path)
    assert restored.known_at == data.available_at.iloc[75]
    assert restored.center == (-37.5,)
    np.testing.assert_allclose(restored.scale, [np.arange(76).std()])
    stamps = data.tail(2).assign(
        known_at=[data.available_at.iloc[23], data.available_at.iloc[88]]
    )
    assert restored.transform(stamps).known_at.tolist() == [
        data.available_at.iloc[75],
        data.available_at.iloc[88],
    ]
    past = restored.transform(stamps, past=True)
    assert past.known_at.equals(stamps.known_at)
    pd.testing.assert_frame_equal(
        past, fitted.transform(stamps, past=True), check_exact=True
    )


def test_local_clock_and_grid_keep_distinct_instants(tmp_path):
    """The local hour repeats when the UTC offset changes in New York."""
    dates = pd.date_range("2025-11-01 22:00Z", periods=7, freq="h")
    data = pd.DataFrame({"ds": dates, "y": np.arange(7)})
    fitted = forecast.SequentialEncoder(
        calendar=("hour", "utc_offset"),
        position=True,
        timezone="America/New_York",
        scale=False,
    ).fit(data, freq="h")
    path = tmp_path / "clock.json"
    fitted.save(path)
    restored = forecast.FittedEncoder.load(path)
    grid = pd.DataFrame({"ds": ["2025-11-02 06:00Z", "2025-11-02 05:00Z"]})
    actual = restored.future(grid)
    assert actual.time_position.tolist() == [2, 1]
    assert actual.time_hour.nunique() == 1
    assert actual.time_utc_offset.tolist() == [-300, -240]


def test_monthly_offsets_and_invalid_dates(tmp_path):
    """Persist the fitted step frequency including nonuniform months."""
    data = (
        _calendar()
        .head(5)
        .assign(ds=pd.date_range("2023-09-01", periods=5, freq="MS"))
    )
    fitted = forecast.SequentialEncoder(position=True, scale=False).fit(
        data, freq="MS"
    )
    path = tmp_path / "monthly.json"
    fitted.save(path)
    restored = forecast.FittedEncoder.load(path)
    grid = pd.DataFrame({"ds": ["2024-03-01", "2024-02-01"]})
    assert restored.future(grid).time_position.tolist() == [2, 1]
    with pytest.raises(ValueError, match="grid"):
        restored.future(grid.assign(ds="2024-02-29"))


def test_refuse_application_functions_without_replacing_archive(tmp_path):
    """A custom encoder must never silently lose a column on reload."""
    path = tmp_path / "time.json"
    data = _calendar()
    first = forecast.SequentialEncoder(calendar=["month"]).fit(data)
    first.save(path)
    second = forecast.SequentialEncoder(
        cyclic=["hour"], custom={"holiday": lambda date: date.day == 1}
    ).fit(data)
    with pytest.raises(ValueError, match="custom timestamp"):
        second.save(path, data_only=True)
    assert first == forecast.FittedEncoder.load(path)


def test_own_function_needs_a_trusted_load(tmp_path):
    """An encoder with a user's function returns as Python objects."""
    data = _calendar()
    fitted = forecast.SequentialEncoder(
        custom={"holiday": lambda date: date.day == 1}
    ).fit(data)
    path = tmp_path / "own"
    fitted.save(path)
    with pytest.raises(ValueError, match="trusted=True"):
        forecast.FittedEncoder.load(path)
    restored = forecast.FittedEncoder.load(path, trusted=True)
    pd.testing.assert_frame_equal(
        restored.transform(data), fitted.transform(data)
    )


def test_destination_failure_cleans_temporary_file(tmp_path):
    """A failed rename preserves earlier files and removes its partial copy."""
    directory = tmp_path / "unwritable"
    directory.mkdir()
    fitted = forecast.SequentialEncoder(position=True).fit(_calendar())
    with pytest.raises(OSError):
        fitted.save(directory)
    assert list(tmp_path.iterdir()) == [directory]


@pytest.fixture(name="archive")
def _archive(tmp_path):
    """Return a valid one-column encoder for corruption checks."""
    path = tmp_path / "test.json"
    forecast.SequentialEncoder(position=True).fit(_calendar()).save(path)
    return path


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("format", "falak-encoder-2"),
        ("unknown", 3),
        ("timezone", "Not/AZone"),
        ("timezone", ["UTC"]),
        ("freq", "0D"),
        ("freq", "MS"),
        ("cyclic", "weekday"),
        ("calendar", ["dow"]),
        ("calendar", ["bogus"]),
        ("columns", ["time_weekday"]),
        ("position", 1),
        ("position", False),
        ("center", [False]),
        ("center", [None]),
        ("center", [float("inf")]),
        ("scale", [0.0]),
        ("scale", [-1.0]),
        ("scale", [float("nan")]),
        ("scale", [0.5, 0.5]),
        ("anchor_ns", -(2**63)),
        ("anchor_ns", False),
        ("known_at_ns", 2**63),
        ("known_at_ns", 0),
        ("known_at_ns", 1e18),
    ],
)
def test_malformed_state(archive, field, value):
    """Reject damaged settings, feature order and nonfinite statistics."""
    record = json.loads(archive.read_text("utf-8"))
    record[field] = value
    archive.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError):
        forecast.FittedEncoder.load(archive)


@pytest.mark.parametrize(
    "payload",
    [
        b"[]",
        b"{}",
        b'{"format": "x","format": "y"}',
        b"[" * 1500 + b"]" * 1500,
        b" " * 20000,
        b"\xff",
    ],
)
def test_unreadable_records(archive, payload):
    """Bound the read and reject ambiguous or malformed JSON."""
    archive.write_bytes(payload)
    with pytest.raises(ValueError):
        forecast.FittedEncoder.load(archive)
