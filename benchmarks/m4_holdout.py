# SPDX-License-Identifier: SUL-1.0
"""Scores a frozen blend and calibrated intervals on the official M4 tests."""

import argparse
import dataclasses
import math
import pathlib

import numpy as np
import pandas as pd

from benchmarks import m4_global

_History = dict[str, np.ndarray]
_Predictions = dict[str, np.ndarray]
_COVERAGE = 0.9


def _scale(history: _History, period: int) -> np.ndarray:
    """Computes per-series training scales at the current forecast origin."""
    scales = np.array(
        [
            np.abs(values[period:] - values[:-period]).mean()
            for values in history.values()
        ]
    )
    if np.any(scales <= 0) or not np.isfinite(scales).all():
        raise ValueError("Seasonal scales must be finite and positive")
    return scales[:, None]


def _last(history: _History) -> np.ndarray:
    return np.array([v[-1] for v in history.values()])[:, None]


def _cut(history: _History, steps: int) -> tuple[_History, np.ndarray]:
    """Trims the same number of observations from each unequal history."""
    earlier = {key: v[:-steps] for key, v in history.items()}
    held = np.stack([v[-steps:] for v in history.values()])
    return earlier, held


def _candidates(split: m4_global.Split, history: _History) -> _Predictions:
    """Fits the same point forecasters at each of three origins."""
    data = split.standardize(history)
    centers = np.array([v.mean() for v in history.values()])[:, None]
    scales = np.array([v.std() for v in history.values()])[:, None]
    preds = {
        "seasonal": np.stack(
            [
                np.resize(v[-split.period :], split.horizon)
                for v in history.values()
            ]
        ),
        "separate": split.separate(data) * scales + centers,
        "pooled": split.pooled(data, "recursive") * scales + centers,
    }
    for values in preds.values():
        if (
            values.shape != (len(history), split.horizon)
            or not np.isfinite(values).all()
        ):
            raise ValueError("Invalid forecast")
    return preds


def _blend(preds: _Predictions, weight: np.ndarray) -> np.ndarray:
    """Combines local ridge and seasonal predictions with a fixed weight."""
    return weight * preds["separate"] + (1 - weight) * preds["seasonal"]


def _weights(
    history: _History, preds: _Predictions, actual: np.ndarray, period: int
) -> np.ndarray:
    """Selects each series' mixture on the first training-only holdout."""
    reference = _last(history)
    scale = _scale(history, period)
    grid = np.linspace(0.0, 1.0, 11)
    errors = []
    for weight in grid:
        prediction = _blend(preds, weight)
        wrong = np.sign(prediction - reference) != np.sign(actual - reference)
        errors.append(np.mean(abs(prediction - actual) / scale + wrong, axis=1))
    return grid[np.argmin(errors, axis=0)][:, None]


def _radii(
    preds: _Predictions, actual: np.ndarray, scales: np.ndarray
) -> _Predictions:
    """Calibrates by lead from a second, disjoint block of labels."""
    rank = math.ceil((len(actual) + 1) * _COVERAGE)
    if rank > len(actual):
        raise ValueError("Too few series to calibrate the intervals")
    result = {}
    for name, prediction in preds.items():
        scores = abs(actual - prediction) / scales
        result[name] = np.sort(scores, axis=0)[rank - 1]
    return result


@dataclasses.dataclass(frozen=True)
class Forecasts:
    """Holds predictions and bounds frozen before opening the test data."""

    split: m4_global.Split
    history: _History
    preds: _Predictions
    radii: _Predictions
    weights: np.ndarray

    @classmethod
    def fit(cls, split: m4_global.Split, history: _History) -> "Forecasts":
        """Chooses the blend, calibrates bounds, then refits on all history."""
        if list(history) != sorted(history):
            raise ValueError("Series must be sorted by ID")
        train, calibration = _cut(history, split.horizon)
        prefix, selection = _cut(train, split.horizon)
        weights = _weights(
            prefix, _candidates(split, prefix), selection, split.period
        )
        validation = _candidates(split, train)
        validation["blend"] = _blend(validation, weights)
        radii = _radii(validation, calibration, _scale(train, split.period))
        preds = _candidates(split, history)
        preds["blend"] = _blend(preds, weights)
        return cls(split, history, preds, radii, weights)

    def score(self, test: pd.DataFrame) -> pd.DataFrame:
        """Compares point and interval errors on the untouched test block."""
        actual = test.to_numpy()
        steps = self.split.horizon
        if (
            list(test.index) != list(self.history)
            or actual.shape != (len(self.history), steps)
            or not np.isfinite(actual).all()
        ):
            raise ValueError("Test labels do not match training series")
        scale = _scale(self.history, self.split.period)
        reference = _last(self.history)
        results = []
        for name, prediction in self.preds.items():
            radius = self.radii[name] * scale
            error = np.abs(actual - prediction)
            miss = np.sign(prediction - reference) != np.sign(
                actual - reference
            )
            excess = np.maximum(0.0, error - radius)
            penalty = 2 * excess / (1 - _COVERAGE)
            results.append(
                pd.DataFrame(
                    {
                        "split": self.split.name,
                        "model": name,
                        "unique_id": np.repeat(list(self.history), steps),
                        "lead": np.tile(
                            np.arange(1, steps + 1), len(self.history)
                        ),
                        "reference": np.repeat(reference, steps),
                        "actual": actual.ravel(),
                        "prediction": prediction.ravel(),
                        "lower": (prediction - radius).ravel(),
                        "upper": (prediction + radius).ravel(),
                        "scaled_error": (error / scale).ravel(),
                        "miss": miss.ravel(),
                        "coverage": (error <= radius).ravel(),
                        "width": (2 * radius / scale).ravel(),
                        "interval_score": (
                            (2 * radius + penalty) / scale
                        ).ravel(),
                        "ridge_weight": (
                            np.repeat(self.weights, steps)
                            if name == "blend"
                            else np.nan
                        ),
                    }
                )
            )
        return pd.concat(results, ignore_index=True)


def main() -> None:
    """Runs the benchmark using the checksummed M4 training and test files."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=pathlib.Path)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()
    splits = (
        m4_global.Split("Weekly", 13, 52, "W-SUN"),
        m4_global.Split("Hourly", 48, 24, "h"),
    )
    forecasts = [
        Forecasts.fit(split, split.history(args.folder)) for split in splits
    ]
    scores = pd.concat(
        [
            fit.score(m4_global.read(args.folder, f"{fit.split.name}-test"))
            for fit in forecasts
        ],
        ignore_index=True,
    )
    results = scores.groupby(["split", "model"], sort=False)[
        ["scaled_error", "miss", "coverage", "width", "interval_score"]
    ].mean()
    print(results.to_string())
    results.to_csv(args.output.with_name(f"{args.output.stem}-summary.csv"))
    scores.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
