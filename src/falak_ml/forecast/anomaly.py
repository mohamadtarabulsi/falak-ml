# SPDX-License-Identifier: SUL-1.0
"""Fit residual detectors once and apply them to later forecasts."""

import dataclasses
import datetime

import numpy as np
import pandas as pd
from scipy import special
from sklearn import ensemble
from sklearn import neighbors

from falak_ml.forecast import _validation
from falak_ml.forecast import scoring
from falak_ml.forecast.anomalies import _cutoff
from falak_ml.forecast.anomalies import _released
from falak_ml.forecast.anomaly_metrics import anomaly_scores

__all__ = ["FittedAnomalyDetector", "anomaly_scores", "fit_anomaly_detector"]

_KEYS = ("unique_id", "horizon")
_METHODS = ("mad", "quantile", "isolation_forest", "lof")
_OUTPUTS = {"residual", "anomaly_score", "n_history", "threshold", "is_anomaly"}
_Cutoff = str | datetime.date | np.datetime64


def _residuals(rows: pd.DataFrame) -> np.ndarray:
    """Computes signed residuals in the original units."""
    with np.errstate(over="ignore"):
        values = rows["actual"].to_numpy(float) - rows["prediction"].to_numpy(
            float
        )
    if not np.isfinite(values).all():
        raise ValueError("Residual exceeds float64 range")
    return values


@dataclasses.dataclass(frozen=True)
class _Detector:
    """Stores fixed training statistics for a single series and lead."""

    count: int
    center: float = 0.0
    scale: float = 1.0
    threshold: float = np.nan
    estimator: (
        ensemble.IsolationForest | neighbors.LocalOutlierFactor | None
    ) = None

    def evaluate(self, residual: np.ndarray) -> np.ndarray:
        """Returns larger scores for observations farther from normal."""
        with np.errstate(over="ignore"):
            standardized = (residual - self.center) / self.scale
        if self.estimator is None:
            values = np.abs(standardized)
        else:
            if isinstance(self.estimator, ensemble.IsolationForest):
                # Splits lie within the training range [-1, 1].
                standardized = standardized.clip(-1, 1)
            elif np.any(np.abs(standardized) > 1e140):
                raise ValueError("Residual too large for neighbor distances")
            values = -self.estimator.score_samples(standardized[:, None])
        if not np.isfinite(values).all():
            raise ValueError("Anomaly score exceeds float64 range")
        return values


def _fit(
    history: np.ndarray, method: str, minimum: int, tail: float
) -> _Detector:
    """Learns a fixed threshold using only residuals released at fit time."""
    count = len(history)
    if count < minimum:
        return _Detector(count)
    if method in ("mad", "quantile"):
        with np.errstate(over="ignore"):
            center = float(np.median(history))
            deviation = np.abs(history - center)
            mad = float(np.median(deviation))
        if not np.isfinite(deviation).all() or not np.isfinite(mad):
            raise ValueError("Training deviations exceed float64 range")
        if method == "quantile":
            limit = np.quantile(deviation, 1 - tail, method="higher")
            return _Detector(count, center, threshold=float(limit))
        if mad == 0:
            return _Detector(count)
        return _Detector(
            count, center, mad, -special.ndtri(tail / 2) / special.ndtri(0.75)
        )

    if history.max() == history.min():
        return _Detector(count)
    scale = float(np.max(np.abs(history)))
    if method == "isolation_forest":
        estimator = ensemble.IsolationForest(contamination=tail, random_state=0)
    else:
        estimator = neighbors.LocalOutlierFactor(
            n_neighbors=min(20, count - 1),
            contamination=tail,
            novelty=True,
            algorithm="kd_tree",
        )
    estimator.fit((history / scale)[:, None])
    return _Detector(
        count, scale=scale, threshold=-estimator.offset_, estimator=estimator
    )


@dataclasses.dataclass(frozen=True)
class FittedAnomalyDetector:
    """A collection of frozen detectors indexed by series and lead."""

    model: str
    as_of: pd.Timestamp
    method: str
    _groups: dict[tuple, _Detector] = dataclasses.field(repr=False)

    def score(
        self, backtest: pd.DataFrame, *, as_of: _Cutoff | None = None
    ) -> pd.DataFrame:
        """Scores later forecasts without updating any training statistics.

        Args:
            backtest: Forecast rows including actual and available_at.
                May contain models and periods outside the scoring set.
            as_of: Optional exclusive observation release cutoff.

        Returns:
            Rows for the fitted model issued at or after the fit cutoff.
            Scores above threshold flag anomalies. Groups with no usable
            detector receive missing scores, thresholds and flags.

        Raises:
            ValueError: Invalid rows, timestamps or numerical overflow.
        """
        if as_of is not None and _cutoff(as_of) <= self.as_of:
            raise ValueError("Score as_of must be later than fit as_of")
        rows = _released(backtest, self.model, as_of)
        if _OUTPUTS.intersection(rows):
            raise ValueError("Anomaly output columns already exist")
        rows = rows.loc[rows["origin"] >= self.as_of].reset_index(drop=True)
        residual = _residuals(rows)
        counts = np.zeros(len(rows), dtype=int)
        scores = np.full(len(rows), np.nan)
        thresholds = np.full(len(rows), np.nan)
        for key, loc in scoring.positions(rows, _KEYS).items():
            detector = self._groups.get(key)
            if detector is None:
                continue
            counts[loc] = detector.count
            if np.isfinite(detector.threshold):
                scores[loc] = detector.evaluate(residual[loc])
                thresholds[loc] = detector.threshold
        flags = pd.array(scores > thresholds, dtype="boolean")
        flags[~np.isfinite(scores)] = pd.NA
        return rows.assign(
            residual=residual,
            n_history=counts,
            anomaly_score=scores,
            threshold=thresholds,
            is_anomaly=flags,
        )


def fit_anomaly_detector(
    backtest: pd.DataFrame,
    *,
    model: str,
    as_of: _Cutoff,
    method: str = "mad",
    min_history: int = 20,
    contamination: float = 0.05,
) -> FittedAnomalyDetector:
    """Fits a residual detector per series and forecast lead.

    Args:
        backtest: Historical forecasts including actual and available_at.
        model: Model whose signed residuals should be monitored.
        as_of: Exclusive training release cutoff, expressed in naive UTC.
        method: One of mad, quantile, isolation_forest or lof.
        min_history: Minimum number of released observations per group.
        contamination: Tail fraction in (0, 0.5]. For MAD the threshold is
            the two-sided normal quantile in units of median deviation.

    Returns:
        A frozen detector for scoring later forecasts, without refitting.

    Raises:
        ValueError: Invalid training rows, empty history or invalid settings.
    """
    cutoff = _cutoff(as_of)
    minimum = _validation.positive(min_history, "min_history")
    if minimum < 2:
        raise ValueError("min_history must be at least 2")
    if not isinstance(method, str) or method not in _METHODS:
        raise ValueError(f"Expected method in {_METHODS}")
    if (
        not isinstance(contamination, (float, np.floating))
        or not 0 < contamination <= 0.5
        or float(contamination) / 2 == 0
    ):
        raise ValueError("Expected contamination in (0, 0.5] with nonzero half")
    rows = _released(backtest, model, cutoff)
    if rows.empty:
        raise ValueError("No residuals released before as_of")
    rows = rows.sort_values(["available_at", "origin"])
    residual = _residuals(rows)
    groups = {
        key: _fit(residual[loc], method, minimum, float(contamination))
        for key, loc in scoring.positions(rows, _KEYS).items()
    }
    return FittedAnomalyDetector(model, cutoff, method, groups)
