# SPDX-License-Identifier: SUL-1.0
"""Compares two forecasting horizons on the same year of UCI bike rentals.

Run from the repository root with the Bike Sharing ZIP as the only argument.
See docs/daily-benchmark.md for the publication schedule and data credit.
"""

import argparse
import datetime
import pathlib
import time
import zipfile

from historical import _read_counts
import numpy as np

from falak_ml import forecasting
from falak_ml import leaderboard
from falak_ml import training

_DAY = datetime.timedelta(days=1)
_YEAR = datetime.datetime(2012, 1, 1, tzinfo=datetime.UTC)
_LAGS = (2, 7, 8, 14)
_REFIT_DAYS = 28
_Counts = dict[datetime.datetime, int]


def _check_inputs(sample: forecasting.DailySeries, counts: _Counts) -> None:
    """Checks every lag, outcome and release time against the original dates."""
    data = sample.data
    for i, origin in enumerate(data.decision_times):
        target = origin + (sample.horizon - 1) * _DAY
        lags = [counts[origin - days * _DAY] for days in _LAGS]
        np.testing.assert_array_equal(data.x[i, : len(_LAGS)], lags)
        np.testing.assert_equal(data.available_at[i], origin - _DAY)
        np.testing.assert_equal(data.label_ends[i], target + _DAY)
        np.testing.assert_equal(data.y[i], counts[target])


def _check_folds(sample: forecasting.DailySeries, train_days: int) -> None:
    """Checks that every fit uses only outcomes known before the first test."""
    data = sample.data
    folds = training.split_folds(
        data, train_days=train_days, test_days=_REFIT_DAYS
    )
    for fold in folds:
        first = fold.test_indices[0]
        origin = data.decision_times[first]
        known = tuple(
            i for i, end in enumerate(data.label_ends) if end < origin
        )
        np.testing.assert_equal(fold.train_indices, known)


def _check_forecasts(
    entry: leaderboard.Entry,
    sample: forecasting.DailySeries,
    counts: _Counts,
) -> None:
    """Reconstructs the latest usable same-weekday total from calendar dates."""
    result = entry.evaluation
    np.testing.assert_equal((result.folds, len(result.predictions)), (14, 366))
    errors = []
    for offset, row in enumerate(result.predictions):
        target = _YEAR + offset * _DAY
        origin = target - (sample.horizon - 1) * _DAY
        np.testing.assert_equal(sample.target_dates[row.row], target.date())
        np.testing.assert_equal(row.decision_time, origin)
        np.testing.assert_equal(row.actual, counts[target])
        prior = target - 7 * _DAY
        while prior + _DAY >= origin:
            prior -= 7 * _DAY
        errors.append(abs(counts[target] - counts[prior]))
    np.testing.assert_equal(entry.gap.benchmark_score, sum(errors) / 366)


def _evaluate(counts: _Counts, horizon: int, baseline: str) -> None:
    """Fits fixed model configurations and reports paired differences in MAE."""
    start = time.perf_counter()
    rows = [
        {
            "ds": day.date().isoformat(),
            "y": count,
            "available_at": (day + _DAY).isoformat(),
        }
        for day, count in counts.items()
    ]
    sample = forecasting.daily_series(rows, lags=_LAGS, horizon=horizon)
    _check_inputs(sample, counts)
    # Align the first target across horizons, even though origins differ.
    train_days = (_YEAR.date() - sample.target_dates[0]).days
    _check_folds(sample, train_days)
    entries = leaderboard.evaluate(
        sample.data,
        task="regression",
        train_days=train_days,
        test_days=_REFIT_DAYS,
        block_size=7,
        models={
            "Ridge": training.make_model(task="regression"),
            "Forest": training.make_model(task="regression", kind="forest"),
        },
        baseline=baseline,
    )
    print(
        f"Horizon {horizon}, weekly seasonal naive ({baseline}) "
        f"MAE {entries[0].gap.benchmark_score:.3f}"
    )
    for entry in entries:
        _check_forecasts(entry, sample, counts)
        gap = entry.gap
        print(
            f"  {entry.name} MAE {entry.evaluation.score:.3f}, "
            f"gap {gap.difference:+.3f}, "
            f"95% interval [{gap.lower:+.3f}, {gap.upper:+.3f}]"
        )
    print(f"  Elapsed {time.perf_counter() - start:.2f} s")


def main() -> None:
    """Verifies the input archive and compares forecasts for all of 2012."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archive", type=pathlib.Path, help="UCI Bike Sharing ZIP"
    )
    args = parser.parse_args()
    try:
        counts = _read_counts(args.archive)
    except (KeyError, OSError, ValueError, zipfile.BadZipFile) as error:
        parser.error(str(error))
    _evaluate(counts, horizon=1, baseline="lag_7")
    _evaluate(counts, horizon=7, baseline="lag_8")


if __name__ == "__main__":
    main()
