# SPDX-License-Identifier: SUL-1.0
"""Exercise external neural windows, chronological selection and replay."""

import dataclasses

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast

pytest.importorskip("torch")


def _rows(key="north", size=10):
    return pd.DataFrame(
        {
            "unique_id": key,
            "ds": pd.date_range("2025-01-01", periods=size),
            "y": np.arange(size, dtype=float),
            "promo": np.arange(size) % 2,
            "weather": -np.arange(size),
            "size": 4.0 if key == "north" else 2.0,
            "known_at": pd.Timestamp("2024-12-31"),
        }
    )


def _recipe(**kwargs):
    return forecast.neural(
        context=3, block_size=2, calendar=False, batch_size=4, **kwargs
    )


def test_streamed_matches_in_memory_and_archive(tmp_path):
    """Compare direct training, validation and streamed prediction."""
    model = _recipe(epochs=2, validation_windows=1)
    raw = _rows(size=12)
    rows = raw.iloc[:10]
    roles = dict(known=["promo"], past=["weather"], static=["size"])
    path = tmp_path / "best.npz"
    fitted = forecast.fit_from_store(
        model,
        [rows.iloc[i : i + 5] for i in range(4)],
        validation=[rows.iloc[5:]],
        best_checkpoint=path,
        **roles,
    )
    reference = model.fit(rows, **roles)
    assert fitted.training == reference.training
    assert fitted.cutoff == reference.cutoff
    assert fitted.fields == reference.fields
    assert len(fitted.training.validation_mae) == 2
    deployed = forecast.load_neural(path)
    future = raw.iloc[10:][["unique_id", "ds", "promo", "known_at"]]
    expected = reference.predict(rows, horizon=2, future=future)
    stream = forecast.predict_from_store(
        deployed, [rows, None], horizon=2, future=[future, future]
    )
    pd.testing.assert_frame_equal(next(stream), expected)
    with pytest.raises(ValueError, match="one future"):
        next(forecast.predict_from_store(fitted, [rows], horizon=2, future=[]))


def test_sequential_ranges_lazy_unequal_and_shifted():
    """Check newest-first stride, sample caps and no repeated shorter series."""
    model = _recipe(
        epochs=1, stride=2, max_samples_per_ts=3, output_chunk_shift=1
    )
    rows = {"north": _rows(size=13), "west": _rows("west", 8)}
    calls = []

    def read(key, start, stop):
        calls.append((key, start, stop))
        return rows[key].iloc[start:stop]

    store = forecast.series_windows(model, {"north": 13, "west": 8}, read)
    assert len(store) == 5
    assert not calls
    fitted = forecast.fit_from_store(model, store, static=["size"])
    assert calls[:5] == [
        ("north", 7, 13),
        ("north", 5, 11),
        ("north", 3, 9),
        ("west", 2, 8),
        ("west", 0, 6),
    ]
    assert sorted(calls[5:]) == sorted(calls[:5])
    got = next(forecast.predict_from_store(fitted, [rows["north"]], horizon=2))
    assert got.ds.dt.day.tolist() == [15, 16]
    for index in (-1, len(store)):
        with pytest.raises(IndexError):
            _ = store[index]
    with pytest.raises(ValueError, match="settings"):
        forecast.fit_from_store(_recipe(epochs=1), store)
    with pytest.raises(ValueError, match="Use series_windows"):
        forecast.fit_from_store(model, [rows["west"]])


def test_resume_matches_and_detects_changed_snapshot(tmp_path):
    """Reload training state for the same snapshot, including its holdout."""
    rows = _rows()
    train = [rows.iloc[:5], rows.iloc[1:6]]
    valid = rows.iloc[5:].copy()
    path = tmp_path / "training.npz"
    short = _recipe(epochs=1, validation_windows=1)
    full = dataclasses.replace(short, epochs=2)
    options = dict(validation=[valid], checkpoint=path)
    forecast.fit_from_store(short, train, **options)
    resumed = forecast.fit_from_store(full, train, resume=True, **options)
    expected = forecast.fit_from_store(full, train, validation=[valid])
    assert expected.training == resumed.training
    valid.loc[9, "y"] *= 2
    with pytest.raises(ValueError):
        forecast.fit_from_store(full, train, resume=True, **options)


def test_bad_splits():
    """Detect globally overlapping labels, even on different series."""
    model = _recipe(epochs=1, validation_windows=1)
    rows = _rows()
    train = [rows.iloc[:5], _rows("west").iloc[3:8]]
    with pytest.raises(ValueError, match="all training"):
        forecast.fit_from_store(model, train, validation=[rows.iloc[4:9]])
    with pytest.raises(ValueError, match="Overlapping"):
        forecast.fit_from_store(
            model, train[:1], validation=[rows.iloc[4:9], rows.iloc[5:]]
        )
    with pytest.raises(ValueError, match="validation_windows"):
        forecast.fit_from_store(model, train)
    with pytest.raises(ValueError, match="validation_windows"):
        forecast.fit_from_store(model, train, validation=[rows.iloc[5:]])
    with pytest.raises(ValueError, match="Duplicate"):
        forecast.fit_from_store(model, train * 2)


def test_validate_release_boundaries_and_consistency():
    """A supplied window cannot bypass training-time feature restrictions."""
    model = _recipe(epochs=1)
    rows = _rows(size=5)
    rows["available_at"] = rows.ds
    late = rows.ds.iloc[3]
    with pytest.raises(ValueError):
        forecast.fit_from_store(
            model, [rows.assign(known_at=late)], known=["promo"]
        )
    rows.loc[0, "available_at"] = late
    with pytest.raises(ValueError):
        forecast.fit_from_store(model, [rows])
    data = _rows()
    changed = data.iloc[1:6].copy()
    changed.loc[2, "y"] = 7
    with pytest.raises(ValueError, match="Inconsistent"):
        forecast.fit_from_store(model, [data.iloc[:5], changed])
    with pytest.raises(ValueError, match="Static"):
        forecast.fit_from_store(
            model,
            [data.iloc[:5], data.iloc[5:].assign(size=2)],
            static=["size"],
        )


def test_reread_after_mutation():
    """A mutable source fails instead of quietly changing the objective."""
    model = _recipe(epochs=1)
    rows = _rows(size=5)

    def mutate(*_):
        rows.loc[0, "y"] += 1
        return rows

    with pytest.raises(ValueError, match="contents changed"):
        forecast.fit_from_store(
            model, forecast.series_windows(model, {"north": 5}, mutate)
        )


def test_bad_ranges_and_empty_data():
    """Fail closed on missing rows, wrong series, lengths and empty stores."""
    model = _recipe(epochs=1)

    def read(*_):
        return _rows()

    for lengths in ({}, {"": 5}, {"a": 4}):
        with pytest.raises(ValueError):
            forecast.series_windows(model, lengths, read)
    store = forecast.series_windows(model, {"north": 6}, read)
    with pytest.raises(ValueError, match="row count"):
        _ = store[0]
    for bad in ([], [_rows()], [None]):
        with pytest.raises(ValueError):
            forecast.fit_from_store(model, bad)
    with pytest.raises(ValueError, match="Empty validation"):
        forecast.fit_from_store(model, [_rows(size=5)], validation=[])


def test_early_stopping_on_two_series_and_two_blocks():
    """Select a checkpoint using both later blocks of each series."""
    model = _recipe(epochs=5, validation_windows=2, patience=1, min_delta=1000)
    data = [_rows(size=10), _rows("west", 10)]
    training = [frame.iloc[:5] for frame in data]
    validation = [
        frame.iloc[start : start + 5] for frame in data for start in (3, 5)
    ]
    fitted = forecast.fit_from_store(
        model, training, validation=validation, static=["size"]
    )
    assert len(fitted.training.validation_mae) == 2
    assert fitted.cutoff == pd.Timestamp("2025-01-10 23:59:59.999999999")
    with pytest.raises(ValueError, match="validation_windows"):
        forecast.fit_from_store(model, training, validation=validation[:-1])
