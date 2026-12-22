# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Nixtla MLForecast 1.1.0, Apache License 2.0.
# Source: mlforecast/lgb_cv.py (LightGBMCV setup, partial_fit and fit).
# Modified to normalize window weights, clip the final batch and evaluate
# release-aware pandas and Polars forecasts across boosting engines.
"""Synchronize training and evaluation across rolling forecast issues."""

from collections import abc
import dataclasses
import numbers

import numpy as np

from falak_ml import _arrays
from falak_ml.forecast import _boosting_engines as engines
from falak_ml.forecast import _boosting_score
from falak_ml.forecast import _boosting_series
from falak_ml.forecast import _objective
from falak_ml.forecast import _validation

SeriesMetric = _boosting_series.SeriesMetric
Metric = _objective.Metric | _boosting_score.Custom
Callback = abc.Callable[[dict], bool | None]


def _weights(windows: int, weights) -> np.ndarray | None:
    """Normalize one vote per window, with optional relative importance."""
    if weights is None:
        return None
    if not isinstance(weights, abc.Sized) or len(weights) != windows:
        raise ValueError("Expected one fold_weight per window")
    if any(isinstance(item, (bool, np.bool_)) for item in weights):
        raise ValueError("Expected numeric fold_weight")
    values = _arrays.numeric(weights, (windows,), "fold_weight")
    if (values < 0).any() or not values.any():
        raise ValueError("Use nonnegative fold_weight with a positive sum")
    scaled = values / values.max()
    return scaled / scaled.sum()


@dataclasses.dataclass(frozen=True, eq=False)
class Policy:
    """Shared scoring, selection and reporting controls."""

    objective: _objective.Objective
    custom: _boosting_score.Custom | _boosting_series.SeriesLoss | None
    weights: np.ndarray | None
    eval_every: int
    min_delta: float
    on_round: Callback | None
    keep_predictions: bool

    @property
    def keys(self) -> tuple[str, ...]:
        """Order the quantities minimized at each evaluation."""
        if isinstance(self.custom, _boosting_series.SeriesLoss):
            return (self.custom.key,)
        if self.custom is not None:
            return ("validation_custom",)
        return tuple("validation_" + name for name in self.objective.keys)

    def improved(self, current: tuple, best: tuple | None) -> bool:
        """Apply an absolute tolerance to the first differing loss."""
        if best is None:
            return True
        for value, previous in zip(current, best):
            if value != previous:
                return float(previous) - float(value) > self.min_delta
        return False

    def stopped(self, summary: dict) -> bool:
        """Allow a callback to stop training without mutating evidence."""
        if self.on_round is None:
            return False
        decision = self.on_round(summary.copy())
        if decision is not None and not isinstance(decision, (bool, np.bool_)):
            raise ValueError("on_round must return a boolean or None")
        return decision is not None and not decision


def _custom(metric, series_metric):
    """Resolve a callable or a metric that needs the series IDs."""
    if series_metric is None:
        if metric in ("mape", "rmse"):
            raise ValueError(f"Pass series_metric={metric!r}, not metric")
        return metric if callable(metric) else None
    if not isinstance(metric, str) or metric != "mae":
        raise ValueError("Use either metric or series_metric")
    return _boosting_series.SeriesLoss(series_metric)


def policy(
    *,
    windows,
    fold_weight,
    eval_every,
    min_delta,
    on_round,
    keep_predictions,
    metric,
    direction,
    direction_penalty,
    horizon_weight,
    series_metric=None,
) -> Policy:
    """Check the evaluation plan before training any fold."""
    custom = _custom(metric, series_metric)
    if custom is not None and (direction or direction_penalty is not None):
        raise ValueError("Custom metrics cannot use direction options")
    if (
        not isinstance(min_delta, numbers.Real)
        or isinstance(min_delta, bool)
        or not 0 <= min_delta <= float(np.finfo(float).max)
    ):
        raise ValueError("min_delta must be finite and nonnegative")
    if on_round is not None and not callable(on_round):
        raise ValueError("on_round must be callable")
    if not isinstance(keep_predictions, bool):
        raise ValueError("keep_predictions must be boolean")
    return Policy(
        _objective.Objective(
            direction,
            "mae" if custom is not None else metric,
            direction_penalty,
            horizon_weight,
        ),
        custom,
        _weights(windows, fold_weight),
        _validation.positive(eval_every, "eval_every"),
        float(min_delta),
        on_round,
        keep_predictions,
    )


def search(folds: list, options: engines.Settings, plan: Policy):
    """Grow every fold in lockstep and score at bounded checkpoints."""
    history, details, retained = [], [], []
    selected, best, predictions = 0, None, ()
    stale = 0
    for start in range(0, options.rounds, plan.eval_every):
        end = min(start + plan.eval_every, options.rounds)
        for fold in folds:
            for iteration in range(start + 1, end + 1):
                fold.advance(iteration)
        metrics, rows = zip(*(fold.evaluate(end, plan) for fold in folds))
        summary = _boosting_score.aggregate(metrics, plan.weights)
        history.append({"iteration": end, **summary})
        details.extend(metrics)
        if plan.keep_predictions:
            retained.extend((end, frame) for frame in rows)
        key = tuple(summary[name] for name in plan.keys)
        if plan.improved(key, best):
            selected, best, predictions, stale = end, key, rows, 0
        else:
            stale += 1
        if plan.stopped(history[-1]) or stale >= options.patience:
            break
    return selected, history, details, predictions, retained
