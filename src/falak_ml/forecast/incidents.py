# SPDX-License-Identifier: SUL-1.0
"""Detect unusual joint behavior and learn incident decisions from labels."""

from collections import abc
import dataclasses
import datetime

import numpy as np
import pandas as pd
from scipy.spatial import distance
from sklearn import base
from sklearn import cluster
from sklearn import linear_model

from falak_ml.forecast import _incidents
from falak_ml.forecast import _validation
from falak_ml.forecast.anomalies import _cutoff

_Cutoff = str | datetime.date | np.datetime64
_RIDGE = 0.01


def _probability(value: float, name: str) -> float:
    if not isinstance(value, (float, np.floating)) or not 0 < float(value) < 1:
        raise ValueError(f"Expected {name} strictly between zero and one")
    return float(value)


def _decisions(
    batch: _incidents.Batch, name: str, decisions: np.ndarray
) -> pd.DataFrame:
    flags = pd.array([pd.NA] * len(batch.rows), dtype="boolean")
    flags[batch.complete] = decisions
    return batch.rows.assign(unique_id=name, is_anomaly=flags)


@dataclasses.dataclass(frozen=True)
class _Distance:
    """Distances in the training coordinate system."""

    scaler: _incidents.Scaler
    basis: np.ndarray
    variances: np.ndarray | None

    def score(self, values: np.ndarray) -> np.ndarray:
        scaled = self.scaler.apply(values)
        if self.variances is None:
            return distance.cdist(scaled, self.basis).min(axis=1)

        # The thin singular vectors span all fitted variation. Orthogonal
        # deviations carry only the diagonal regularizer's variance.
        projected = scaled @ self.basis.T
        squared = np.sum(np.square(projected) / self.variances, axis=1)
        if self.basis.shape[0] < self.basis.shape[1]:
            residual = scaled - projected @ self.basis
            squared += np.sum(np.square(residual), axis=1) / _RIDGE
        return np.sqrt(squared)


def _distance(
    values: np.ndarray, method: str, clusters: int | None
) -> _Distance:
    scaler = _incidents.Scaler.fit(values)
    scaled = scaler.apply(values)
    if not isinstance(method, str):
        raise ValueError("Expected mahalanobis or kmeans")
    if method == "mahalanobis":
        if clusters is not None:
            raise ValueError("clusters applies only to kmeans")
        # Avoid constructing a square covariance matrix on wide panels.
        _, singular, basis = np.linalg.svd(scaled, full_matrices=False)
        variances = np.square(singular) / len(scaled) + _RIDGE
        return _Distance(scaler, basis, variances)
    if method != "kmeans":
        raise ValueError("Expected mahalanobis or kmeans")
    count = (
        2 if clusters is None else _validation.positive(clusters, "clusters")
    )
    if count > len(np.unique(scaled, axis=0)):
        raise ValueError("More clusters than distinct training vectors")
    fit = cluster.KMeans(n_clusters=count, n_init=5, random_state=0).fit(scaled)
    return _Distance(scaler, fit.cluster_centers_, None)


@dataclasses.dataclass(frozen=True)
class JointDetector:
    """A frozen multivariate distance and its held-out calibration scores."""

    as_of: pd.Timestamp
    method: str
    alpha: float
    n_history: int
    n_calibration: int
    _signals: _incidents.Signals = dataclasses.field(repr=False)
    _metric: _Distance = dataclasses.field(repr=False)
    _reference: np.ndarray = dataclasses.field(repr=False)

    def score(
        self, data: pd.DataFrame, *, as_of: _Cutoff | None = None
    ) -> pd.DataFrame:
        """Scores later windows, using the latest release of all inputs.

        Args:
            data: The fitted series and columns. Include preceding dates to
                provide context for the first window.
            as_of: Optional exclusive cutoff for incoming releases.

        Returns:
            One row per date with unique_id "joint", distance anomaly_score,
            empirical tail p_value and is_anomaly. Incomplete windows abstain.
        """
        batch = _incidents.evaluation(data, self._signals, self.as_of, as_of)
        return self._score(batch)

    def _score(self, batch: _incidents.Batch) -> pd.DataFrame:
        """Scores prealigned windows, retaining dates of missing inputs."""
        valid = batch.complete
        scores = np.full(len(valid), np.nan)
        tail = scores.copy()
        if valid.any():
            scores[valid] = self._metric.score(batch.vectors[valid])
            smaller = np.searchsorted(self._reference, scores[valid])
            size = self.n_calibration + 1
            tail[valid] = (size - smaller) / size
        return _decisions(batch, "joint", tail[valid] <= self.alpha).assign(
            anomaly_score=scores, p_value=tail
        )


def fit_joint_detector(
    data: pd.DataFrame,
    *,
    as_of: _Cutoff,
    calibration: int,
    model: str | None = None,
    columns: abc.Sequence[str] = (),
    horizon: int = 1,
    window: int = 1,
    method: str = "mahalanobis",
    alpha: float = 0.05,
    clusters: int | None = None,
) -> JointDetector:
    """Fits a joint distance and calibrates its upper tail on later dates.

    Args:
        data: A backtest or a table with unique_id, ds, available_at and
            score columns. Use naive UTC datetimes.
        as_of: Exclusive release cutoff for fitting and calibration.
        calibration: Number of final complete windows to hold out.
        model: Required for forecast data. Omit for standalone signals.
        columns: Signals per series. Defaults to signed forecast residual.
        horizon: One forecast lead, shared by all components.
        window: Number of trailing scheduled dates in each vector.
        method: Regularized "mahalanobis" or nearest-centroid "kmeans".
        alpha: Flag an empirical upper-tail rank at or below this fraction.
        clusters: Number of centers for kmeans, default two.

    Returns:
        A fitted detector. Training windows must have been published before
        the first calibration window began.

    Raises:
        ValueError: Invalid records, options or insufficient history.
    """
    cutoff = _cutoff(as_of)
    batch = _incidents.training(data, model, columns, horizon, window, cutoff)
    return _calibrate(
        batch,
        as_of=cutoff,
        calibration=calibration,
        method=method,
        alpha=alpha,
        metric_fn=lambda values: _distance(values, method, clusters),
    )


def _calibrate(
    batch: _incidents.Batch,
    *,
    as_of: pd.Timestamp,
    calibration: int,
    method: str,
    alpha: float,
    metric_fn: abc.Callable,
) -> JointDetector:
    """Fits a metric on releases preceding the entire calibration block."""
    count = _validation.positive(calibration, "calibration")
    level = _probability(alpha, "alpha")
    valid = np.flatnonzero(batch.complete)
    if count >= len(valid):
        raise ValueError("Insufficient complete windows for calibration")
    if level < 1 / (count + 1):
        raise ValueError("Increase calibration or alpha to allow a rejection")
    reserve = valid[-count:]
    start = reserve[0] + 1 - batch.signals.window
    first = batch.rows["origin"].iloc[start:].min()
    train = batch.rows["available_at"].lt(first).to_numpy()
    if train.sum() < 2:
        raise ValueError("Need at least two windows before calibration")
    metric = metric_fn(batch.vectors[train])
    scores = metric.score(batch.vectors[reserve])
    return JointDetector(
        as_of,
        method,
        level,
        int(train.sum()),
        count,
        batch.signals,
        metric,
        np.sort(scores),
    )


@dataclasses.dataclass(frozen=True)
class EventAggregator:
    """A classifier fitted to complete signal windows and incident labels."""

    as_of: pd.Timestamp
    threshold: float
    n_history: int
    _signals: _incidents.Signals = dataclasses.field(repr=False)
    _scaler: _incidents.Scaler = dataclasses.field(repr=False)
    _estimator: base.BaseEstimator = dataclasses.field(repr=False)

    def predict(
        self, checks: pd.DataFrame, *, as_of: _Cutoff | None = None
    ) -> pd.DataFrame:
        """Aggregates component decisions for origins after fitting.

        Args:
            checks: Same input schema and IDs as at fit time. Include context
                for trailing windows.
            as_of: Optional exclusive observation release cutoff.

        Returns:
            One row per date with unique_id "event", event_probability and
            is_anomaly. Incomplete windows abstain.

        Raises:
            ValueError: Invalid signals, cutoff or classifier output.
        """
        batch = _incidents.evaluation(checks, self._signals, self.as_of, as_of)
        valid = batch.complete
        scores = np.full(len(valid), np.nan)
        if valid.any():
            values = self._scaler.apply(batch.vectors[valid])
            proba = np.asarray(self._estimator.predict_proba(values))
            if (
                proba.shape != (len(values), 2)
                or proba.dtype.kind not in "iuf"
                or not np.all((proba >= 0) & (proba <= 1))
                or not np.allclose(proba.sum(axis=1), 1)
            ):
                raise ValueError("Expected binary class probabilities")
            scores[valid] = proba[:, 1]
        return _decisions(
            batch, "event", scores[valid] >= self.threshold
        ).assign(event_probability=scores)


def fit_event_aggregator(
    checks: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    columns: abc.Sequence[str],
    as_of: _Cutoff,
    model: str | None = None,
    horizon: int = 1,
    window: int = 1,
    threshold: float = 0.5,
    classifier: base.BaseEstimator | None = None,
) -> EventAggregator:
    """Learns a single incident decision from multiple series or rules.

    Args:
        checks: Output of detect or a stream of released signals.
        labels: Event log with ds, available_at and boolean is_anomaly.
            At most one incident label per date. Missing labels are ignored.
        columns: Numeric scores or boolean flags per series.
        as_of: Exclusive cutoff for both signal and label releases.
        model: Required when checks contain forecast data.
        horizon: One forecast lead shared by the series.
        window: Number of scheduled dates per trailing signal window.
        threshold: Minimum predicted probability to raise an alert.
        classifier: Cloneable binary classifier with predict_proba, default
            L2-regularized logistic regression.

    Returns:
        A frozen event model fitted to standardized signal windows.

    Raises:
        ValueError: Invalid records, settings or fewer than two classes.
    """
    cutoff = _cutoff(as_of)
    level = _probability(threshold, "threshold")
    batch = _incidents.training(checks, model, columns, horizon, window, cutoff)
    events = _incidents.events(labels, cutoff, batch.rows["ds"])
    valid = batch.complete & events.notna().to_numpy()
    truth = events[valid].to_numpy(dtype=int)
    if len(np.unique(truth)) != 2:
        raise ValueError("Need both event classes on released signal windows")
    values = batch.vectors[valid]
    scaler = _incidents.Scaler.fit(values)
    if classifier is None:
        estimator = linear_model.LogisticRegression(max_iter=1000)
    elif base.is_classifier(classifier) and callable(
        getattr(classifier, "predict_proba", None)
    ):
        estimator = base.clone(classifier)
    else:
        raise ValueError("Expected a binary classifier with predict_proba")
    estimator.fit(scaler.apply(values), truth)
    if not np.array_equal(estimator.classes_, [0, 1]):
        raise ValueError("Expected classifier classes in order [0, 1]")
    return EventAggregator(
        cutoff, level, len(truth), batch.signals, scaler, estimator
    )
