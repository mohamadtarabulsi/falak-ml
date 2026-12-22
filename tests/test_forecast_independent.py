# SPDX-License-Identifier: SUL-1.0
"""Verifies isolation of fits, calibration and selection on local calendars."""

import threading

import numpy as np
import pandas as pd
import pytest

from falak_ml import forecast
from falak_ml.forecast import baselines
from falak_ml.forecast.independent import run_independent

_LAST = {"last": forecast.seasonal(1)}


def _series(name, start, periods, freq="D", rate=1):
    return pd.DataFrame(
        {
            "unique_id": name,
            "ds": pd.date_range(start, periods=periods, freq=freq),
            "y": rate * (1 + np.arange(periods)),
        }
    )


@pytest.fixture(name="mixed")
def _mixed():
    """Builds irregular panel edges, including overlapping index values."""
    return pd.concat(
        [
            _series("NA", "2024-03-03", 10, "W-SUN", rate=3),
            _series("001", "2025-01-01", 12),
        ]
    ).sample(frac=1, random_state=12)


def test_csv_keeps_ids_and_pools_individual_errors(tmp_path, mixed):
    path = tmp_path / "series.csv"
    mixed.to_csv(path, index=False)
    result = run_independent(
        path,
        _LAST,
        frequencies={"NA": "W-SUN"},
        horizon=2,
        windows=2,
        ensemble=False,
        select=False,
        level=None,
    )
    assert result.future.unique_id.tolist() == ["001", "001", "NA", "NA"]
    assert result.future.ds.tolist() == list(
        pd.to_datetime(["2025-01-13", "2025-01-14", "2024-05-12", "2024-05-19"])
    )
    assert result.future.prediction.tolist() == [12, 12, 30, 30]
    assert "actual" not in result.future
    assert "lower" not in result.future
    assert "direction_accuracy" not in result.leaderboard
    # Each window scores absolute errors of 1, 2, 3 and 6.
    row = result.leaderboard.iloc[0]
    assert row.n == 8
    assert row.mae == pytest.approx(3.0)
    assert row.rmse == pytest.approx(np.sqrt(12.5))


def test_matches_separate_fits_with_local_model_selection(mixed):
    models = {"last": forecast.seasonal(1), "pair": forecast.seasonal(2)}
    options = dict(horizon=2, windows=5, step=1, level=0.5, direction=True)
    mixed.loc[mixed.unique_id == "NA", "y"] %= 2
    original = mixed.copy()
    result = run_independent(
        mixed, models, freq="W-SUN", frequencies={"001": "D"}, **options
    )
    pd.testing.assert_frame_equal(mixed, original)
    assert "direction_accuracy" in result.leaderboard
    assert (result.leaderboard.n == 20).all()
    for key, group in mixed.groupby("unique_id"):
        freq = "D" if key == "001" else "W-SUN"
        expected = forecast.run(group, models, freq=freq, **options)
        for attr in ("future", "backtest"):
            rows = getattr(result, attr)
            actual = rows.loc[rows.unique_id == key].reset_index(drop=True)
            pd.testing.assert_frame_equal(actual, getattr(expected, attr))
    selected = result.future.query("model == 'auto' and horizon == 1")
    assert selected.selected_model.tolist() == ["last", "pair"]


def test_only_released_labels_and_features_reach_each_fit():
    hourly = _series(1, "2025-04-04", 10, "h")
    daily = _series(2, "2024-01-01", 9)
    hourly["available_at"] = hourly.ds + pd.Timedelta(2, "h")
    daily["available_at"] = daily.ds
    for series in (hourly, daily):
        series.loc[len(series) - 1, "y"] = np.nan
    data = pd.concat([hourly, daily], ignore_index=True).assign(
        known_at="2023-12-31", price=4, unused=999
    )
    seen = []

    def observe(history, future, *, freq):
        key = history.unique_id.iat[0]
        assert set(history.unique_id) == set(future.unique_id) == {key}
        assert list(history) == ["unique_id", "ds", "y", "price"]
        assert list(future) == ["unique_id", "ds", "price"]
        seen.append((freq, history.y.iat[-1], len(future)))
        return forecast.seasonal(1)(history, future, freq=freq)

    options = dict(
        frequencies={"1": "h"}, horizon=1, windows=1, known=["price"]
    )
    result = run_independent(data, {"watch": observe}, **options)
    assert seen == [("h", 6, 3), ("h", 7, 3), ("D", 7, 1), ("D", 8, 1)]
    assert result.future.groupby("unique_id").bridge.first().to_dict() == {
        "1": 2,
        "2": 0,
    }
    data.loc[9, "known_at"] = "2025-04-04 09:00:00"
    with pytest.raises(ValueError, match="known_at") as caught:
        run_independent(data, _LAST, **options)
    assert "Series '1' with freq='h'" in caught.value.__notes__


def test_later_series_cannot_change_earlier_predictions_or_intervals(mixed):
    options = dict(
        frequencies={"NA": "W-SUN"},
        horizon=1,
        windows=4,
        max_history=3,
        level=0.5,
        calibration_window=2,
    )
    initial = run_independent(mixed, _LAST, **options)
    mixed.loc[mixed.unique_id == "001", "y"] += 10000
    altered = run_independent(mixed, _LAST, **options)
    for attr in ("future", "backtest"):
        left, right = getattr(initial, attr), getattr(altered, attr)
        pd.testing.assert_frame_equal(
            left[left.unique_id == "NA"], right[right.unique_id == "NA"]
        )
    assert (initial.future.n_train == 3).all()
    assert (initial.future.n_calibration == 2).all()


def test_default_lineup_and_implicit_id():
    data = _series("drop", "2025-05-01", 30).drop(columns="unique_id")
    result = run_independent(data, horizon=1, windows=1)
    assert set(result.future.unique_id) == {"series"}
    assert set(result.future.model) == {
        *forecast.defaults(),
        "auto",
        "ensemble",
    }


@pytest.mark.parametrize(
    ("data", "message"),
    [
        (1, "DataFrame"),
        (pd.DataFrame(), "nonempty"),
        (pd.DataFrame([[1, 1]], columns=["unique_id"] * 2), "distinct"),
        (pd.DataFrame({"unique_id": ["a", None]}), "unique_id"),
        (pd.DataFrame({"unique_id": ["1", 1]}), "unique_id"),
    ],
)
def test_rejects_bad_inputs_before_grouping(data, message):
    with pytest.raises(ValueError, match=message):
        run_independent(data, _LAST, horizon=1, windows=1)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        (dict(frequencies=[]), "frequencies"),
        (dict(frequencies={"other": "D"}), "other"),
        (dict(frequencies={1: "D"}), "Unknown"),
        (dict(frequencies={"001": None}), "freq"),
        (dict(models=["seasonal"]), "models"),
        (dict(models={}), "models"),
    ],
)
def test_checks_overrides_and_models(mixed, options, message):
    with pytest.raises(ValueError, match=message):
        run_independent(mixed, horizon=1, windows=1, **options)


def test_rejects_inconsistent_default_names(monkeypatch, mixed):
    lineups = iter([_LAST, {"other": forecast.seasonal(1)}])
    monkeypatch.setattr(baselines, "defaults", lambda season: next(lineups))
    with pytest.raises(ValueError, match="Inconsistent model names"):
        run_independent(
            mixed, frequencies={"NA": "W-SUN"}, horizon=1, windows=1
        )


@pytest.mark.parametrize("workers", [1, 2])
def test_calendar_gaps_still_fail(mixed, workers):
    missing = (mixed.unique_id == "NA") & (mixed.y == 9)
    with pytest.raises(ValueError) as caught:
        run_independent(
            mixed[~missing],
            _LAST,
            frequencies={"NA": "W-SUN"},
            workers=workers,
            horizon=1,
            windows=1,
        )
    assert "Series 'NA' with freq='W-SUN'" in caught.value.__notes__


@pytest.mark.parametrize("workers", [None, True, 0, -2, 1.5, "2"])
def test_rejects_invalid_worker_counts(mixed, workers):
    with pytest.raises(ValueError, match="workers"):
        run_independent(mixed, _LAST, horizon=1, windows=1, workers=workers)


def test_concurrent_fits_preserve_the_sequential_run(mixed):
    """Both IDs must reach each origin concurrently for the barrier to open."""
    barrier = threading.Barrier(2, timeout=15)

    def synchronized(history, future, *, freq):
        barrier.wait()
        return _LAST["last"](history, future, freq=freq)

    options = dict(
        horizon=2,
        windows=3,
        level=0.5,
        frequencies={"NA": "W-SUN"},
        direction=True,
    )
    expected = run_independent(mixed, _LAST, **options)
    result = run_independent(
        mixed, {"last": synchronized}, workers=np.int64(2), **options
    )
    for attr in ("backtest", "future", "leaderboard"):
        pd.testing.assert_frame_equal(
            getattr(result, attr), getattr(expected, attr)
        )
