# SPDX-License-Identifier: SUL-1.0
"""Checks walk-forward regression on appliance energy or Beijing PM2.5.

Supply a local UCI archive. See docs/series.md for provenance, download
commands, publication assumptions and expected results.
"""

import argparse
import bisect
import csv
import dataclasses
import datetime
import hashlib
import io
import pathlib
import zipfile

import numpy as np

from falak_ml import dataset
from falak_ml import training

_DAY = datetime.timedelta(days=1)
_Readings = dict[datetime.datetime, float]


@dataclasses.dataclass(frozen=True)
class Source:
    """Pins one uncompressed CSV and its sampling and evaluation schedule."""

    member: str
    size: int
    sha256: str
    target: str
    step: datetime.timedelta
    train_days: int
    test_days: int


_SOURCES = {
    "energy": Source(
        "energydata_complete.csv",
        11_979_363,
        "2820bf712ad0275cb18b85a05250926100d8e65ebb9f4d2d016ca91ea152a25d",
        "Appliances",
        datetime.timedelta(minutes=10),
        60,
        14,
    ),
    "beijing": Source(
        "PRSA_data_2010.1.1-2014.12.31.csv",
        2_010_494,
        "4127f868775e31b3956522adc0ec75af8937dde6a3896e8beed3a376c6d27f1c",
        "pm2.5",
        datetime.timedelta(hours=1),
        365,
        90,
    ),
}


def _read(path: pathlib.Path, source: Source) -> _Readings:
    """Checks the input hash before parsing, retaining only observed targets."""
    with zipfile.ZipFile(path) as archive:
        with archive.open(source.member) as stream:
            raw = stream.read(source.size + 1)
    if hashlib.sha256(raw).hexdigest() != source.sha256:
        raise ValueError(f"Unexpected SHA-256 for {source.member}")
    readings = {}
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8"))):
        if row[source.target] == "NA":
            continue
        if "date" in row:
            time = datetime.datetime.fromisoformat(row["date"])
        else:
            time = datetime.datetime(
                int(row["year"]),
                int(row["month"]),
                int(row["day"]),
                int(row["hour"]),
            )
        # Use a fixed clock for both series, preserving their recorded spacing.
        readings[time.replace(tzinfo=datetime.UTC)] = float(row[source.target])
    return readings


def _lagged(readings: _Readings, source: Source) -> dataset.Dataset:
    """Uses exact timestamps so missing observations never shorten a lag."""
    times = []
    values = []
    for time in sorted(readings):
        lags = (time - 2 * source.step, time - _DAY, time - 7 * _DAY)
        if all(lag in readings for lag in lags):
            times.append(time)
            values.append([readings[lag] for lag in lags])
    # Each reading resolves one interval later. The immediately preceding
    # reading would resolve exactly at the decision and is therefore excluded.
    return dataset.Dataset(
        decision_times=tuple(times),
        available_at=tuple(time - source.step for time in times),
        label_ends=tuple(time + source.step for time in times),
        features=("two_intervals_ago", "yesterday", "last_week"),
        target=source.target,
        x=np.asarray(values, dtype=np.float64),
        y=np.asarray([readings[time] for time in times], dtype=np.float64),
    )


def _check(data: dataset.Dataset, source: Source) -> None:
    """Recomputes predictions independently with augmented least squares."""
    result = training.evaluate(
        data,
        task="regression",
        train_days=source.train_days,
        test_days=source.test_days,
    )
    times = data.decision_times
    start = times[0] + source.train_days * _DAY
    left = first = bisect.bisect_left(times, start)
    estimates = []
    references = []
    folds = []
    targets = data.y
    if targets is None:
        raise ValueError("Expected targets")
    window = 0
    while start <= times[-1]:
        # Outcomes ending exactly at the cutoff remain unavailable. Locate
        # the boundary by timestamp even when the first test reading is late.
        stop = bisect.bisect_left(data.label_ends, start)
        start += source.test_days * _DAY
        right = bisect.bisect_left(times, start)
        if right > left:
            train = data.x[:stop]
            center = train.mean(axis=0)
            scale = train.std(axis=0)
            scale[scale == 0] = 1
            # Centering y removes the intercept. The identity rows impose
            # the same unit ridge penalty as the default regression model.
            design = np.vstack(
                ((train - center) / scale, np.eye(train.shape[1]))
            )
            mean = targets[:stop].mean()
            response = np.r_[targets[:stop] - mean, np.zeros(train.shape[1])]
            weights = np.linalg.lstsq(design, response, rcond=None)[0]
            test = (data.x[left:right] - center) / scale
            estimates.extend(mean + test @ weights)
            references.extend([np.median(targets[:stop])] * (right - left))
            folds.extend([window] * (right - left))
        window += 1
        left = right

    rows = result.predictions
    np.testing.assert_equal(result.folds, len(set(folds)))
    np.testing.assert_array_equal([p.fold for p in rows], folds)
    np.testing.assert_array_equal(
        [p.row for p in rows], range(first, len(times))
    )
    np.testing.assert_array_equal([p.actual for p in rows], targets[first:])
    np.testing.assert_array_equal([p.reference for p in rows], references)
    np.testing.assert_allclose(
        [p.prediction for p in rows], estimates, rtol=0, atol=1e-8
    )
    actual = targets[first:]
    np.testing.assert_allclose(
        result.score, np.mean(np.abs(actual - estimates)), rtol=0, atol=1e-8
    )
    np.testing.assert_allclose(
        result.reference_score,
        np.mean(np.abs(actual - references)),
        rtol=0,
        atol=1e-8,
    )
    persistence = np.mean(np.abs(actual - data.x[first:, 0]))
    print(f"Verified {len(rows)} predictions across {result.folds} folds.")
    print(f"Usable rows {len(times)}")
    print(f"Ridge MAE {result.score:.6f}")
    print(f"Training median MAE {result.reference_score:.6f}")
    print(f"Persistence MAE {persistence:.6f}")


def main() -> None:
    """Runs one historical benchmark without downloading any data."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("series", choices=_SOURCES)
    parser.add_argument("archive", type=pathlib.Path)
    args = parser.parse_args()
    source = _SOURCES[args.series]
    try:
        data = _lagged(_read(args.archive, source), source)
    except (KeyError, OSError, ValueError, zipfile.BadZipFile) as error:
        parser.error(str(error))
    _check(data, source)


if __name__ == "__main__":
    main()
