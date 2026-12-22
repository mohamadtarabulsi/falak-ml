# SPDX-License-Identifier: SUL-1.0
"""Scores staged forecast windows on their original target scale."""

from collections import abc
import dataclasses
import math
import numbers

import numpy as np
import pandas as pd

from falak_ml.forecast import _balanced
from falak_ml.forecast import _boosting_series
from falak_ml.forecast import _lead_weights
from falak_ml.forecast import _objective
from falak_ml.forecast import scoring

Custom = abc.Callable[[np.ndarray, np.ndarray, np.ndarray], float]


def _weights(rows, policy):
    """Combines positive lead and example weights, up to a common factor."""
    leads = _lead_weights.row_weights(rows, policy)
    if "sample_weight" not in rows:
        return leads
    examples = rows["sample_weight"].to_numpy()
    if leads is None:
        return examples
    # Preserve ordinary products exactly. Rescale in log space when the
    # individual factors fit in a float but their products do not.
    with np.errstate(over="ignore", under="ignore"):
        product = leads * examples
        if np.isfinite(product).all() and (product > 0).all():
            return product
        combined = np.log(leads) + np.log(examples)
        return np.exp(combined - combined.max())


def _components(rows, weights, point, actual, reference):
    """Computes the five ranking components on one validation issue."""
    groups = dataclasses.replace(
        _balanced.Groups.from_rows(rows), weights=weights
    )
    parts = groups.measure(point, actual, reference)
    if "sample_weight" in rows:
        # Horizon weights are constant within each lead. Observation weights
        # can differ across series, including for the worst-lead component.
        error = scoring.percentage_errors(point, actual) / 200
        loss = (error + scoring.wrong_way(point, actual, reference)) / 2
        examples = rows["sample_weight"].to_numpy()
        maxima = np.zeros(len(groups.lead_counts))
        np.maximum.at(maxima, groups.lead, examples)
        relative = examples / maxima[groups.lead]
        totals = np.bincount(groups.lead, weights=loss * relative)
        parts[-1] = (totals / np.bincount(groups.lead, weights=relative)).max()
    return parts


def _custom(metric, actual, point, weights):
    """Expose copies and normalized weights to a user-supplied loss."""
    relative = (
        np.ones(len(actual)) if weights is None else weights / weights.max()
    )
    return _checked(
        metric(actual.copy(), point.copy(), relative / relative.sum())
    )


def _checked(value):
    """Validate a scalar before comparing it with earlier rounds."""
    limit = float(np.finfo(float).max)
    if (
        not isinstance(value, numbers.Real)
        or isinstance(value, bool)
        or not -limit <= value <= limit
    ):
        raise ValueError("Custom metric must return a finite real loss")
    return float(value)


def measure(
    rows: pd.DataFrame,
    objective: _objective.Objective,
    custom: Custom | _boosting_series.SeriesLoss | None = None,
) -> dict:
    """Returns diagnostics and the requested loss on positive-weight rows."""
    point = rows["prediction"].to_numpy()
    actual = rows["actual"].to_numpy()
    reference = rows["reference"].to_numpy()
    weights = _weights(rows, objective.horizon_weight)
    errors = _objective.Objective().errors(point, actual)
    scale = errors.max() or 1.0
    result = {
        "validation_mae": _lead_weights.mean(errors / scale, weights) * scale
    }
    if isinstance(custom, _boosting_series.SeriesLoss):
        result[custom.key] = _checked(
            custom.evaluate(rows, errors, weights, objective.horizon_weight)
        )
    elif custom is not None:
        result["validation_custom"] = _custom(custom, actual, point, weights)
    if objective.metric == "smape":
        result["validation_smape"] = _lead_weights.mean(
            scoring.percentage_errors(point, actual), weights
        )
    if objective.track:
        result["validation_miss_rate"] = _lead_weights.mean(
            scoring.wrong_way(point, actual, reference), weights
        )
    if objective.balanced is not None:
        parts = _components(rows, weights, point, actual, reference)
        result["validation_loss"] = float(parts @ objective.balanced.weights)
    elif objective.direction_penalty is not None:
        result["validation_loss"] = objective.penalized(
            result["validation_" + objective.metric],
            result["validation_miss_rate"],
        )
    if not all(math.isfinite(value) for value in result.values()):
        raise ValueError("Validation loss must be finite")
    return result


def aggregate(
    metrics: tuple[dict, ...], weights: np.ndarray | None = None
) -> dict:
    """Average scores by issue, independent of each window's row count."""

    def mean(name):
        if weights is None:
            try:
                return math.fsum(row[name] / len(metrics) for row in metrics)
            except OverflowError:
                # Rounding a divided maximum float up can overflow its sum.
                pass
        values = np.asarray([row[name] for row in metrics])
        scale = np.abs(values).max() or 1.0
        scaled = values / scale
        mean_score = scaled.mean() if weights is None else scaled @ weights
        return float(np.clip(mean_score, -1, 1) * scale)

    return {
        name: mean(name)
        for name in metrics[0]
        if name.startswith("validation_") and name != "validation_rows"
    }


def by_horizon(
    rows: pd.DataFrame,
    objective: _objective.Objective,
    custom: Custom | _boosting_series.SeriesLoss | None = None,
) -> pd.DataFrame:
    """Summarizes the selected forecasts at each positive-weight lead."""
    # User callbacks operate on complete windows. Do not call them a second
    # time on partial windows when building the diagnostic table.
    if not isinstance(custom, _boosting_series.SeriesLoss) or callable(
        custom.metric
    ):
        custom = None
    return pd.DataFrame(
        [
            {
                "origin": origin,
                "horizon": lead,
                "validation_rows": len(part),
                **measure(part, objective, custom),
            }
            for (origin, lead), part in rows.groupby(["origin", "horizon"])
        ]
    )
