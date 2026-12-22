# SPDX-License-Identifier: SUL-1.0
"""Checks daily bike rental forecasts against an independent NumPy fit.

Pass the UCI Bike Sharing ZIP as the only argument. See docs/historical.md
for attribution, the assumed publication schedule and the expected results.
"""

import argparse
import csv
import datetime
import hashlib
import io
import pathlib
import tempfile
import zipfile

import numpy as np
from numpy import typing as npt

from falak_ml import dataset
from falak_ml import schema
from falak_ml import training

_DIGEST = "a6bcf826782d3c0fbfdcbeead17cd0884185a0dafe8ff10cd48a874ee7ba18be"
_FIRST = datetime.datetime(2011, 1, 1, tzinfo=datetime.UTC)
_DAY = datetime.timedelta(days=1)
_Array = npt.NDArray[np.float64]
_Counts = dict[datetime.datetime, int]


def _read_counts(path: pathlib.Path) -> _Counts:
    """Checks the exact daily input bytes before parsing the two fields."""
    with zipfile.ZipFile(path) as archive:
        with archive.open("day.csv") as stream:
            # Bound decompression and detect extra bytes after the expected CSV.
            data = stream.read(57_569 + 1)
    if hashlib.sha256(data).hexdigest() != _DIGEST:
        raise ValueError("Unexpected day.csv SHA-256. See docs/historical.md.")
    counts = {}
    for index, row in enumerate(csv.DictReader(io.StringIO(data.decode()))):
        day = _FIRST + index * _DAY
        if row["dteday"] != day.date().isoformat():
            raise ValueError("Expected consecutive daily observations")
        counts[day] = int(row["cnt"])
    np.testing.assert_equal(len(counts), 731)
    return counts


def _read_dataset(counts: _Counts, path: pathlib.Path) -> dataset.Dataset:
    """Builds lagged inputs by calendar date and loads a strict CSV."""
    lags = (2, 7)
    spec = schema.FeatureSchema(
        tuple(
            schema.Feature(
                f"lag{lag}", "UCI-275/day.csv/cnt", f"lag{lag}-v1", "rentals", 0
            )
            for lag in lags
        )
    )
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "decision_time",
                "available_at",
                "label_end",
                "target",
                *spec.names,
                *spec.columns,
            ]
        )
        for day, target in counts.items():
            if day - max(lags) * _DAY not in counts:
                continue
            dates = [day - lag * _DAY for lag in lags]
            # Assume the total for each calendar day resolves one day later.
            published = [date + _DAY for date in dates]
            metadata = []
            for time, field in zip(published, spec.features, strict=True):
                metadata.extend((time, field.source, field.version, field.unit))
            writer.writerow(
                [day, max(published), day + _DAY, target]
                + [counts[date] for date in dates]
                + metadata
            )
    return dataset.read_csv(path, features=spec.names, schema=spec)


def _ridge(x: _Array, y: _Array, start: int) -> _Array:
    """Solves the normal equations using only strictly resolved labels."""
    # Yesterday's count becomes available exactly at the cutoff.
    train = x[: start - 1]
    target = y[: start - 1]
    test = x[start : start + 28]
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    design = np.column_stack((np.ones(len(train)), (train - mean) / scale))
    # Ridge alpha is one. The constant column has no penalty.
    system = design.T @ design + np.diag([0.0, 1.0, 1.0])
    weights = np.linalg.solve(system, design.T @ target)
    return weights[0] + ((test - mean) / scale) @ weights[1:]


def _check_folds(data: dataset.Dataset) -> None:
    """Checks every split against integer offsets on the complete calendar."""
    for index, day in enumerate(data.decision_times):
        np.testing.assert_equal(day, _FIRST + (index + 7) * _DAY)
        np.testing.assert_equal(data.label_ends[index], day + _DAY)
        np.testing.assert_equal(data.available_at[index], day - _DAY)
        np.testing.assert_equal(
            data.feature_times[index], (day - _DAY, day - 6 * _DAY)
        )
    folds = training.split_folds(data, train_days=365, test_days=28)
    for start, fold in zip(range(365, 724, 28), folds, strict=True):
        np.testing.assert_equal(fold.train_indices, tuple(range(start - 1)))
        np.testing.assert_equal(fold.purged_indices, (start - 1,))
        np.testing.assert_equal(
            fold.test_indices, tuple(range(start, min(start + 28, 724)))
        )


def _check_reference(result: training.Evaluation, y: _Array) -> None:
    """Checks each frozen fold median and the observation-weighted MAE."""
    # Exclude the count released exactly at the first decision of each fold.
    medians = [np.median(y[: start - 1]) for start in range(365, len(y), 28)]
    held_out = y[365:]
    expected = np.repeat(medians, 28)[: len(held_out)]
    np.testing.assert_array_equal(
        [row.reference for row in result.predictions], expected
    )
    # Integer counts make every median an exact multiple of half a rental.
    losses = np.abs(expected - held_out)
    np.testing.assert_equal(losses.sum(), 725_976.5)
    np.testing.assert_equal(result.reference_score, losses.mean())


def _check_results(
    result: training.Evaluation, counts: _Array, expected: _Array
) -> None:
    """Compares held-out identifiers, forecasts, losses and the pooled MAE."""
    rows = result.predictions
    np.testing.assert_equal((result.folds, len(rows)), (13, 359))
    np.testing.assert_equal(result.metric, "Mean absolute error")
    for index, row in enumerate(rows, 365):
        np.testing.assert_equal(
            (row.row, row.fold), (index, (index - 365) // 28)
        )
        np.testing.assert_equal(row.decision_time, _FIRST + (index + 7) * _DAY)
    actual = np.array([row.actual for row in rows])
    predicted = np.array([row.prediction for row in rows])
    np.testing.assert_array_equal(actual, counts[372:])
    losses = np.abs(expected - counts[372:])
    np.testing.assert_allclose(predicted, expected, atol=1e-8, rtol=0)
    np.testing.assert_allclose(
        np.abs(predicted - actual), losses, atol=1e-8, rtol=0
    )
    np.testing.assert_allclose(result.score, losses.mean(), atol=1e-8, rtol=0)
    np.testing.assert_allclose(
        result.score, 991.7866812258235, atol=1e-8, rtol=0
    )
    _check_reference(result, counts[7:])
    # Persistence carries forward the most recent strictly available total.
    baseline = np.abs(counts[370:-2] - counts[372:])
    np.testing.assert_equal(baseline.sum(), 398_354)
    print(f"Verified {len(rows)} predictions across {result.folds} folds.")
    print(f"Ridge MAE {result.score:.6f} rentals")
    print(f"Training median MAE {result.reference_score:.6f} rentals")
    print(f"Persistence MAE {baseline.mean():.6f} rentals")
    difference = np.max(np.abs(predicted - expected))
    print(f"Maximum prediction difference {difference:.3g} rentals")


def main() -> None:
    """Runs the public training API and a separate array-based calculation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=pathlib.Path, help="UCI Bike Sharing ZIP"
    )
    args = parser.parse_args()
    try:
        daily = _read_counts(args.archive)
    except (KeyError, OSError, ValueError, zipfile.BadZipFile) as error:
        parser.error(str(error))
    with tempfile.TemporaryDirectory() as folder:
        data = _read_dataset(daily, pathlib.Path(folder) / "observations.csv")
    result = training.evaluate(
        data, task="regression", train_days=365, test_days=28
    )
    # The reference uses the original totals, independent of the derived CSV.
    counts = np.array(list(daily.values()), dtype=np.float64)
    x = np.column_stack((counts[5:-2], counts[:-7]))
    y = counts[7:]
    np.testing.assert_array_equal(data.x, x)
    np.testing.assert_array_equal(data.y, y)
    _check_folds(data)
    predictions = [_ridge(x, y, start) for start in range(365, 724, 28)]
    _check_results(result, counts, np.concatenate(predictions))


if __name__ == "__main__":
    main()
