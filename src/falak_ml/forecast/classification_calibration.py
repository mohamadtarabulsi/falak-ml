# SPDX-License-Identifier: SUL-1.0
"""Fits class temperatures on earlier, released out-of-sample outcomes."""

import dataclasses
import numbers

import numpy as np
import pandas as pd
from scipy import optimize
from scipy import special

from falak_ml.forecast import _validation
from falak_ml.forecast import classification_evaluation as evaluation
from falak_ml.forecast import classification_metrics as metrics
from falak_ml.forecast import scoring
from falak_ml.forecast.anomalies import _Cutoff, _cutoff
from falak_ml.forecast.classification_evaluation import _published

_AUDIT = ("temperature", "n_calibration", "calibration_end")


@dataclasses.dataclass(frozen=True)
class ClassificationReplay:
    """Contains released forecasts and comparable evaluations on those rows."""

    calibrated: pd.DataFrame
    before: evaluation.ClassificationEvaluation
    after: evaluation.ClassificationEvaluation


@dataclasses.dataclass(frozen=True)
class _Settings:
    """Holds checked settings for a temperature fit at each origin."""

    keys: tuple[str, ...]
    minimum: int
    window: int | None
    bounds: tuple[float, float]


def _settings(by, min_rows, window, bounds) -> _Settings:
    """Checks grouping and numeric limits before a cold start or fit."""
    if (
        not isinstance(by, tuple)
        or any(name not in ("unique_id", "horizon") for name in by)
        or len(set(by)) != len(by)
    ):
        raise ValueError("Use a tuple of distinct unique_id and horizon keys")
    minimum = _validation.positive(min_rows, "min_rows")
    if window is not None:
        window = _validation.positive(window, "window")
        if window < minimum:
            raise ValueError("window must cover at least min_rows")
    if (
        not isinstance(bounds, tuple)
        or len(bounds) != 2
        or any(
            not isinstance(item, numbers.Real)
            or isinstance(item, (bool, np.timedelta64))
            for item in bounds
        )
        or not 0.01 <= bounds[0] < 1 < bounds[1] <= 100
    ):
        raise ValueError("Use temperature bounds 0.01 <= low < 1 < high <= 100")
    return _Settings(("model", *by), minimum, window, bounds)


def _logits(matrix: np.ndarray) -> np.ndarray:
    """Protects logarithms for absent classes and exact zero probabilities."""
    return np.log(np.maximum(matrix, np.finfo(float).eps))


def _temperature(
    logits: np.ndarray, actual: np.ndarray, bounds: tuple[float, float]
) -> float:
    """Minimizes log loss, convex in the inverse temperature."""
    correct = logits[np.arange(len(logits)), actual]

    def derivative(inverse: float) -> float:
        scaled = special.softmax(inverse * logits, axis=1)
        return float(np.mean((scaled * logits).sum(axis=1) - correct))

    # Flat likelihoods (uniform class probabilities) need no adjustment.
    if abs(derivative(1.0)) <= 1e-14:
        return 1.0
    low, high = bounds
    if derivative(1.0 / high) >= 0:
        return high
    if derivative(1.0 / low) <= 0:
        return low
    return 1.0 / optimize.brentq(derivative, 1.0 / high, 1.0 / low)


@dataclasses.dataclass(frozen=True)
class _Evidence:
    """Stores the sorted releases and aligned forecast inputs for one group."""

    released: pd.DatetimeIndex
    logits: np.ndarray
    actual: np.ndarray

    def fit(
        self, origin: pd.Timestamp, settings: _Settings
    ) -> tuple[float, int, pd.Timestamp | None]:
        """Finds eligible rows by time and retains all ties at the boundary."""
        stop = int(self.released.searchsorted(origin, side="left"))
        if not stop:
            return 1.0, 0, None
        start = 0
        if settings.window is not None and stop > settings.window:
            oldest = self.released[stop - settings.window]
            start = int(self.released.searchsorted(oldest, side="left"))
        value = 1.0
        if stop - start >= settings.minimum:
            value = _temperature(
                self.logits[start:stop],
                self.actual[start:stop],
                settings.bounds,
            )
        return value, stop - start, self.released[stop - 1]


def _evidence(
    history: pd.DataFrame, classes: tuple, keys: tuple[str, ...]
) -> dict[tuple, _Evidence]:
    """Orders forecasts by publication and matches classes by name."""
    if history.empty:
        columns = {
            label[5:]
            for label in history
            if isinstance(label, str) and label.startswith("prob_")
        }
        if set(classes) != columns:
            raise ValueError("Expected the same classes in history and future")
        return {}
    scoring.check_times(history, history=True)
    labels, matrix = metrics.distributions(history)
    if set(classes) != set(labels):
        raise ValueError("Expected the same classes in history and future")
    logits = _logits(matrix[:, [labels.index(label) for label in classes]])
    actual = metrics.encode(history["actual"], classes)
    metrics.encode(history["prediction"], classes)
    metrics.check_targets(history, actual)
    releases = pd.DatetimeIndex(history["available_at"])
    result = {}
    for key, rows in scoring.positions(history, keys).items():
        order = rows[releases[rows].argsort(kind="stable")]
        name = (key,) if len(keys) == 1 else key
        result[name] = _Evidence(releases[order], logits[order], actual[order])
    return result


def _apply(
    released: pd.DataFrame, future: pd.DataFrame, settings: _Settings
) -> pd.DataFrame:
    """Scales each group independently, preserving forecasts in input order."""
    classes, matrix = metrics.distributions(future)
    metrics.encode(future["prediction"], classes)
    evidence = _evidence(released, classes, settings.keys)
    temperatures = np.ones(len(future))
    counts = np.zeros(len(future), dtype=int)
    ends = np.full(len(future), None, dtype=object)
    groups = scoring.positions(future, (*settings.keys, "origin"))
    for key, rows in groups.items():
        if key[:-1] in evidence:
            temperatures[rows], counts[rows], ends[rows] = evidence[
                key[:-1]
            ].fit(key[-1], settings)
    changed = temperatures != 1.0
    if changed.any():
        matrix[changed] = special.softmax(
            _logits(matrix[changed]) / temperatures[changed, None], axis=1
        )
    output = future.copy()
    output[[f"prob_{label}" for label in classes]] = matrix
    output["temperature"] = temperatures
    output["n_calibration"] = counts
    output["calibration_end"] = pd.DatetimeIndex(ends).as_unit("ns")
    return output


def calibrate_classification(
    history: pd.DataFrame,
    future: pd.DataFrame,
    *,
    labels: pd.DataFrame | None = None,
    by: tuple[str, ...] = ("horizon",),
    min_rows: int = 20,
    window: int | None = None,
    bounds: tuple[float, float] = (0.25, 4.0),
) -> pd.DataFrame:
    """Recalibrates model probabilities from released out-of-sample forecasts.

    Args:
        history: Historical forecasts with actual and available_at, or past
            forecasts paired with a separate label table. Use predictions
            generated without seeing the corresponding outcomes.
        future: Forecasts to calibrate, possibly at several origins.
        labels: Optional truth with unique_id, ds, y and available_at.
        by: Additional grouping keys selected from horizon and unique_id.
            Each model always has a separate fit.
        min_rows: Minimum eligible forecasts before fitting a temperature.
        window: Optional count of most recently published forecasts per
            group. Includes all rows tied at the oldest retained timestamp.
        bounds: Minimum and maximum admissible temperature, straddling one.

    Returns:
        A copy with adjusted probabilities and three audit columns.
        n_calibration counts eligible rows in the window. calibration_end
        gives the latest included release, strictly earlier than origin.
        temperature is one until sufficient evidence is available.
        Original hard decisions are retained.

    Raises:
        ValueError: For inconsistent forecasts, labels or settings.
    """
    settings = _settings(by, min_rows, window, bounds)
    scoring.check_times(future, history=False)
    if future.empty or set(
        (*_AUDIT, "action", "expected_cost", "realized_cost")
    ).intersection(future):
        raise ValueError("Expected nonempty, uncalibrated future forecasts")
    metrics.check_targets(future)
    released = _published(
        history, labels, future["origin"].max(), allow_empty=True
    )
    return _apply(released, future, settings)


def replay_classification(
    history: pd.DataFrame,
    *,
    as_of: _Cutoff,
    labels: pd.DataFrame | None = None,
    by: tuple[str, ...] = ("horizon",),
    min_rows: int = 20,
    window: int | None = None,
    bounds: tuple[float, float] = (0.25, 4.0),
    bins: int = 10,
    costs: pd.DataFrame | None = None,
) -> ClassificationReplay:
    """Replays calibration at each origin and evaluates the same released rows.

    Args:
        history: Out-of-sample forecasts as in calibrate_classification.
        as_of: Exclusive UTC cutoff for evaluating newly published outcomes.
        labels: Optional truth table with publication timestamps.
        by: Additional keys for both calibration and evaluation.
        min_rows: Minimum eligible group size to apply temperature scaling.
        window: Optional recent history size, including publication ties.
        bounds: Admissible temperature range.
        bins: Equal-width reliability bins for each class.
        costs: Optional action costs accepted by class_decisions.

    Returns:
        Calibrated forecasts with their audit columns and a pair of full
        evaluations including reliability bins, log loss, Brier score, and
        optional decisions. Both reports include cold starts.

    Raises:
        ValueError: If no outcomes are released or the inputs are invalid.
    """
    cutoff = _cutoff(as_of)
    released = _published(history, labels, cutoff)
    calibrated = calibrate_classification(
        released,
        released,
        by=by,
        min_rows=min_rows,
        window=window,
        bounds=bounds,
    )

    def report(frame: pd.DataFrame) -> evaluation.ClassificationEvaluation:
        return evaluation.evaluate_classification(
            frame, as_of=cutoff, by=by, bins=bins, costs=costs
        )

    return ClassificationReplay(
        calibrated, report(released), report(calibrated)
    )
