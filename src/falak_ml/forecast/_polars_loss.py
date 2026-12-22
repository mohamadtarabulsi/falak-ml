# SPDX-License-Identifier: SUL-1.0
"""Compare native Polars forecasts with released labels and fold histories."""

import numpy as np

from falak_ml.forecast import (
    _balanced,
    _lead_weights,
    _objective,
)
from falak_ml.forecast._tuning_loss import _mean, _scalar
from falak_ml.forecast.data import _library


def _aggregate(loss, rows, data):
    """Average one score per origin, preserving nanosecond cutoffs."""
    history = data.select("unique_id", "ds", "y", "available_at").drop_nulls(
        "y"
    )
    costs = []
    for fold in rows.partition_by("origin", maintain_order=True):
        cutoff = fold["origin"].to_physical()[0]
        train = history.filter(history["available_at"].to_physical() < cutoff)
        costs.append(_scalar(loss(fold, train_df=train)))
    return _mean(costs)


def ranking(leads, metric, direction, direction_penalty, horizon_weight):
    """Use one validated ranking policy for tuning and multi-model runs."""
    policy = _lead_weights.validate(horizon_weight, leads[-1])
    if policy is not None and not any(policy[lead - 1] for lead in leads):
        raise ValueError("No requested lead has a positive horizon weight")
    return _objective.PredictorObjective(
        direction, metric, direction_penalty, policy
    )


def _intervals(rows, actual, weights):
    """Exclude unsupported intervals from both weighted denominators."""
    lower, upper = (rows[key].to_numpy() for key in ("lower", "upper"))
    valid = ~np.isnan(lower) & ~np.isnan(upper)
    count = int(valid.sum())
    if count == 0:
        return dict(n_intervals=0, coverage=None, mean_width=None)
    lower, upper = lower[valid], upper[valid]
    hits = (lower <= actual[valid]) & (actual[valid] <= upper)
    if weights is not None:
        weights = weights[valid]
    try:
        with np.errstate(over="raise"):
            widths = upper - lower
    except FloatingPointError as error:
        raise ValueError("Interval width exceeded numeric range") from error
    scale = widths.max() or 1.0
    return dict(
        n_intervals=count,
        coverage=float(_lead_weights.mean(hits, weights)),
        mean_width=float(_lead_weights.mean(widths / scale, weights) * scale),
    )


def _released(frame, objective):
    """Filter unreleased and unscored rows before checking references."""
    rows = frame.drop_nulls("y")
    weights = None
    if objective.horizon_weight is not None:
        policy = np.asarray(objective.horizon_weight)
        weights = policy[rows["horizon"].to_numpy() - 1]
        rows = rows.filter(weights > 0)
        weights = weights[weights > 0]
    if rows.is_empty():
        raise ValueError("No released outcomes with positive horizon weight")
    if rows["reference"].null_count():
        raise ValueError("Each series needs a released direction reference")
    return rows, weights


def positions(rows, weights):
    """Encode series and lead groups for native panel comparison."""
    _, lead, counts = np.unique(
        rows["horizon"].to_numpy(), return_inverse=True, return_counts=True
    )
    ids = np.unique(rows["unique_id"].to_numpy(), return_inverse=True)[1]
    pairs = np.column_stack((ids, lead))
    pair = np.unique(pairs, axis=0, return_inverse=True)[1].reshape(-1)
    return _balanced.Groups(pair, lead, counts, weights)


def _metrics(name, rows, objective, weights, details):
    """Compare values and directions on a common set of eligible rows."""
    point, actual, reference = (
        rows[key].to_numpy() for key in ("prediction", "y", "reference")
    )
    groups = positions(rows, weights)
    parts = groups.measure(point, actual, reference)
    errors = _objective.Objective().errors(point, actual)
    peak = errors.max()
    scale = peak or 1.0
    mae = _lead_weights.mean(errors / scale, weights) * scale
    scores = {
        "model": name,
        "n": len(rows),
        "mae": float(mae),
        "smape": float(200 * parts[0]),
        "miss_rate": float(parts[1]),
    }
    if details or objective.metric == "rmse":
        scores["rmse"] = float(
            _lead_weights.rmse(errors / scale, peak, weights)
        )
    if details or objective.metric == "wape":
        ratio = _lead_weights.wape(errors, actual, peak, weights)
        if objective.metric == "wape" and not np.isfinite(ratio):
            raise ValueError(
                "WAPE needs a nonzero weighted absolute target sum"
            )
        scores["wape"] = float(ratio) if np.isfinite(ratio) else None
    if "lower" in rows.columns:
        scores.update(_intervals(rows, actual, weights))
    if objective.balanced is not None:
        for key, value in zip(_balanced.COMPONENTS, parts):
            scores[f"error_{key}"] = float(value)
        scores["loss"] = float(parts @ objective.balanced.weights)
    elif objective.direction_penalty is not None:
        scores["loss"] = float(
            objective.penalized(scores[objective.metric], scores["miss_rate"])
        )
    return scores


def evaluate(name, frame, objective, loss, data):
    """Use the same value and direction objectives as the panel tuner."""
    engine = _library("polars")
    rows, weights = _released(frame, objective)
    scores = _metrics(name, rows, objective, weights, False)
    if loss is not None:
        scores["loss"] = _aggregate(loss, rows, data)
    return engine.DataFrame([scores])


def leaderboard(frame, objective, models):
    """Rank models stably without counting a forecast once per interval."""
    engine = _library("polars")
    keys = ["model"]
    if "level" in frame.columns:
        keys.append("level")
    summaries = []
    for group in frame.partition_by(keys, maintain_order=True):
        rows, weights = _released(group, objective)
        scores = _metrics(rows["model"][0], rows, objective, weights, True)
        if "level" in keys:
            scores["level"] = rows["level"][0]
        summaries.append(scores)
    # CV rows are sorted by model name. Preserve the caller's tie order
    # across models and the requested coverage order within each model.
    priority = {name: rank for rank, name in enumerate(models)}
    summaries.sort(key=lambda summary: priority[summary["model"]])
    schema = {"wape": engine.Float64}
    if "lower" in frame.columns:
        schema.update(coverage=engine.Float64, mean_width=engine.Float64)
    board = engine.DataFrame(summaries, schema_overrides=schema)
    return board.sort(objective.keys, maintain_order=True)
