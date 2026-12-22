# SPDX-License-Identifier: SUL-1.0
"""Window metrics calibrated on held-out, fully released observations."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd
from scipy import stats
from sklearn import base

from falak_ml import _arrays
from falak_ml.forecast import _incidents
from falak_ml.forecast import incidents
from falak_ml.forecast.anomalies import _cutoff, _Cutoff
from falak_ml.forecast.incidents import _calibrate, _distance


@dataclasses.dataclass(frozen=True, eq=False)
class _Transport:
    """Mean of marginal 1-Wasserstein distances in training units."""

    scaler: _incidents.Scaler
    reference: np.ndarray

    def score(self, values: np.ndarray) -> np.ndarray:
        """Measures distribution shift over each complete trailing window."""
        width = self.reference.shape[1]
        rows = self.scaler.apply(values.reshape(-1, width))
        scores = []
        for window in rows.reshape(len(values), -1, width):
            scores.append(
                np.mean(
                    [
                        stats.wasserstein_distance(past, recent)
                        for past, recent in zip(self.reference.T, window.T)
                    ]
                )
            )
        return np.asarray(scores)


@dataclasses.dataclass(frozen=True, eq=False)
class _Outlier:
    """Adapter for estimators with the PyOD decision convention."""

    scaler: _incidents.Scaler
    estimator: object

    def score(self, values: np.ndarray) -> np.ndarray:
        """Checks shape and finiteness of the estimator's scores."""
        decisions = self.estimator.decision_function(self.scaler.apply(values))
        return _arrays.numeric(np.asarray(decisions), (len(values),), "scores")


def _metric(values, window, estimator):
    if estimator is None:
        # Keep each training endpoint once. Overlapping windows otherwise
        # inflate the weight of middle dates relative to the boundaries.
        endpoints = values.reshape(len(values), window, -1)[:, -1, :]
        scaler = _incidents.Scaler.fit(endpoints)
        return _Transport(scaler, scaler.apply(endpoints))
    scaler = _incidents.Scaler.fit(values)
    fitted = base.clone(estimator)
    fitted.fit(scaler.apply(values))
    return _Outlier(scaler, fitted)


def fit_window_detector(
    data: pd.DataFrame,
    *,
    as_of: _Cutoff,
    calibration: int,
    model: str | None = None,
    columns: abc.Sequence[str] = (),
    horizon: int = 1,
    window: int = 1,
    method: str = "wasserstein",
    alpha: float = 0.05,
    estimator: object | None = None,
) -> incidents.JointDetector:
    """Calibrates window distances on a later block of complete observations.

    Args:
        data: Forecast backtest or table of timestamped standalone scores.
        as_of: Exclusive release cutoff for training and calibration.
        calibration: Number of complete trailing windows held out at the end.
        model: A single model name for forecasts. Omit for standalone scores.
        columns: Numeric signals for each series. Defaults to signed residual.
        horizon: Only use forecasts from this lead.
        window: Number of scheduled dates per observation.
        method: "wasserstein" or "pyod".
        alpha: Flag empirical upper tail probabilities at or below this level.
        estimator: For "pyod", a cloneable outlier detector with fit and
            decision_function. Higher scores must indicate stronger anomalies.

    Returns:
        A joint detector with the same score interface as fit_joint_detector.
    """
    if method not in ("wasserstein", "pyod"):
        raise ValueError("Expected wasserstein or pyod")
    cutoff = _cutoff(as_of)
    batch = _incidents.training(data, model, columns, horizon, window, cutoff)
    return fit_batch(
        batch,
        as_of=cutoff,
        calibration=calibration,
        method=method,
        alpha=alpha,
        estimator=estimator,
    )


def fit_batch(
    batch: _incidents.Batch,
    *,
    as_of: pd.Timestamp,
    calibration: int,
    method: str,
    alpha: float,
    estimator: object | None,
    clusters: int | None = None,
) -> incidents.JointDetector:
    """Fits a detector on one component or all columns of an aligned batch."""
    if method in ("wasserstein", "pyod") and clusters is not None:
        raise ValueError("clusters applies only to kmeans")
    if method == "wasserstein":
        if estimator is not None:
            raise ValueError("estimator applies only to pyod")
    elif method == "pyod":
        if not all(
            callable(getattr(estimator, name, None))
            for name in ("fit", "decision_function", "get_params")
        ):
            raise ValueError("Expected a cloneable outlier estimator")
    else:
        if estimator is not None:
            raise ValueError("estimator applies only to pyod")

    def metric(values):
        if method in ("wasserstein", "pyod"):
            return _metric(values, batch.signals.window, estimator)
        return _distance(values, method, clusters)

    return _calibrate(
        batch,
        as_of=as_of,
        calibration=calibration,
        method=method,
        alpha=alpha,
        metric_fn=metric,
    )
