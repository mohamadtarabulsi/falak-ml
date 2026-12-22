# SPDX-License-Identifier: SUL-1.0
"""Custom decision losses on paired, released forecasts."""

from collections import abc
import functools
import math

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import _blends_grid
from falak_ml.forecast import _score_grid
from falak_ml.forecast import scoring
from falak_ml.forecast.anomalies import _Cutoff, _cutoff
from falak_ml.forecast.distribution import _matrix, _models
from falak_ml.forecast.scoring import _values

_KEYS = _score_grid.KEY
_RESERVED = {*_KEYS, "model", "n", "n_targets"}
_REDUCTIONS = {
    "sum": math.fsum,
    "mean": lambda x: float(np.mean(x, dtype=np.longdouble)),
    "min": np.min,
    "max": np.max,
}


def _metrics(metrics):
    """Checks the report schema before any callbacks are invoked."""
    if not isinstance(metrics, abc.Mapping) or not metrics:
        raise ValueError("Expected a nonempty mapping of named metrics")
    for name, metric in metrics.items():
        if (
            not isinstance(name, str)
            or not name
            or name.strip() != name
            or not name.isprintable()
            or name in _RESERVED
            or not callable(metric)
        ):
            raise ValueError("Expected valid metric names and callables")
    return dict(metrics)


def _axes(by, aggregate, reduction, series_weight, horizon_weight):
    """Returns the retained row keys and validates aggregation options."""
    axes = _blends_grid.labels(aggregate, "aggregate")
    if not set(axes).issubset(("unique_id", "horizon")):
        raise ValueError("Aggregate only over unique_id and horizon")
    keep = [key for key in _KEYS if key not in axes]
    if not set(_blends_grid.labels(by, "by")).issubset(keep):
        raise ValueError("Group only by retained forecast keys")
    if "unique_id" in axes and series_weight is not None:
        raise ValueError("Cannot apply series_weight to aggregated series")
    if "horizon" in axes and horizon_weight is not None:
        raise ValueError("Cannot apply horizon_weight to aggregated leads")
    if isinstance(reduction, str) and reduction in _REDUCTIONS:
        if not axes and reduction != "sum":
            raise ValueError("Specify aggregate to use a reduction")
        return keep, _REDUCTIONS[reduction]
    if not callable(reduction) or not axes:
        raise ValueError("Expected a named reduction or an aggregate callable")
    return keep, reduction


def _published(frames, keep, as_of):
    """Checks complete baskets on the original schedule before censoring."""
    if len(keep) < len(_KEYS):
        grid = frames[0][[*_KEYS, "ds"]].drop_duplicates(ignore_index=True)
        if "unique_id" not in keep:
            sizes = grid.groupby(["origin", "horizon"], observed=True)
            if (sizes.size() != grid.unique_id.nunique()).any() or (
                sizes.ds.nunique() != 1
            ).any():
                raise ValueError("Expected all series on aligned calendars")
        if "horizon" not in keep:
            sizes = grid.groupby(["origin", "unique_id"], observed=True).size()
            if (sizes != grid.horizon.max()).any():
                raise ValueError("Expected complete horizons starting at one")
    if as_of is None:
        return frames
    cutoff = _cutoff(as_of)
    selected = []
    for frame in frames:
        frame = frame.reset_index(drop=True)
        release = frame.groupby(keep, observed=True)["available_at"].transform(
            "max"
        )
        part = frame.loc[release < cutoff]
        if part.empty:
            raise ValueError("No complete published observations")
        selected.append(part)
    return tuple(selected)


def _points(frame):
    """Extracts marginal medians without assuming a joint distribution."""
    if "sample" not in frame and "quantile" not in frame:
        scoring.check_times(frame, history=True)
        yield frame
        return
    for model in _models(frame):
        rows, labels, values = _matrix(model, history=True)
        if "sample" in frame:
            rows["prediction"] = np.median(
                values.astype(np.longdouble), axis=1
            ).astype(float)
        elif 0.5 in labels:
            rows["prediction"] = values[:, np.searchsorted(labels, 0.5)]
        else:
            raise ValueError("Include quantile 0.5 for custom scores")
        yield rows


def _paired(frames, weights):
    """Restricts the schema and checks truth across models before reducing."""
    values = ["actual", "prediction"]
    if all("reference" in frame for frame in frames):
        values.append("reference")
    columns = ["model", *_KEYS, "ds", "available_at", *values]
    parts = []
    for frame in frames:
        for point in _points(frame.reset_index(drop=True)):
            part = point[columns].copy()
            part.attrs.clear()
            part.columns.name = None
            for name in values:
                part[name] = _values(part, name)
            parts.append(part)
    rows = pd.concat(parts, ignore_index=True)
    if "reference" in values:
        group = ["unique_id", "origin"]
        if (rows.groupby(group, observed=True).reference.nunique() > 1).any():
            raise ValueError("Conflicting reference for one origin")
    supported = _score_grid.paired(rows, weights)
    if supported.empty:
        raise ValueError("No published observations with positive weight")
    return supported.sort_values(_KEYS, ignore_index=True), values


def _reduce(rows, values, keep, reducer):
    """Collapses complete baskets in stable order, carrying priorities."""
    if len(keep) == len(_KEYS):
        return rows.assign(n_targets=1)

    def apply(column):
        result = reducer(column.to_numpy(copy=True))
        return _arrays.numeric(result, (), "reduced value").item()

    operations = {
        "ds": "max",
        "available_at": "max",
        "priority": "first",
        "lead_weight": "first",
        "n_targets": "size",
        **dict.fromkeys(values, apply),
    }
    groups = rows.assign(n_targets=1).groupby(
        ["model", *keep], sort=False, observed=True
    )
    result = groups.agg(operations).reset_index()
    for name in set(values) - {"prediction"}:
        if (result.groupby(keep, observed=True)[name].nunique() > 1).any():
            raise ValueError("Reduction must be deterministic across models")
    return result


def _benchmark(rows, keep, baseline):
    """Pairs the baseline after reduction using the remaining forecast keys."""
    if baseline is None:
        return rows
    if not isinstance(baseline, str) or baseline not in set(rows.model):
        raise ValueError("Expected a model name for baseline")
    base = rows.loc[rows.model == baseline, [*keep, "prediction"]]
    return rows.merge(
        base.rename(columns={"prediction": "benchmark"}),
        on=keep,
        validate="many_to_one",
    )


def _score(group, *, metrics):
    """Gives every metric its own input with a fresh, positional index."""
    record = {"n": len(group), "n_targets": int(group.n_targets.sum())}
    weights = group.priority.to_numpy(
        dtype=np.longdouble
    ) * group.lead_weight.to_numpy(dtype=np.longdouble)
    weights /= weights.sum()
    data = group.drop(
        columns=["model", "priority", "lead_weight", "weight"],
        errors="ignore",
    ).reset_index(drop=True)
    data["weight"] = weights.astype(float)
    if (data.weight == 0).any():
        raise ValueError("Normalized weight is below float64 range")
    for name, metric in metrics.items():
        result = metric(data.copy(deep=True))
        if isinstance(result, pd.Series) and not result.index.equals(
            data.index
        ):
            raise ValueError(f"Misaligned Series returned by {name}")
        if np.ndim(result) == 0:
            record[name] = _arrays.numeric(result, (), name).item()
        else:
            losses = _arrays.numeric(result, (len(data),), name)
            record[name] = float(np.average(losses, weights=weights))
    return record


def custom_scores(
    frame: pd.DataFrame,
    *others: pd.DataFrame,
    metrics: abc.Mapping[str, abc.Callable[[pd.DataFrame], object]],
    by: abc.Sequence[str] = (),
    aggregate: abc.Sequence[str] = (),
    reduction: str | abc.Callable[[np.ndarray], float] = "sum",
    series_weight: abc.Mapping[str | int, float] | None = None,
    horizon_weight: abc.Sequence[float] | None = None,
    baseline: str | None = None,
    as_of: _Cutoff | None = None,
) -> pd.DataFrame:
    """Scores paired forecasts with custom losses or group statistics.

    Args:
        frame: Historical point, sample or quantile forecasts.
        *others: Distinct models covering exactly the same forecast keys.
            Each distribution contributes its marginal median.
        metrics: Named functions receiving a fresh table of actual, prediction,
            weight, ds, available_at, n_targets and retained keys. Includes
            reference if all inputs have it and benchmark if requested.
            Return one finite scalar per group or a numeric loss vector in
            row order for automatic weighted averaging. Scalar functions
            handle weights themselves. Weights sum to one in each group.
        by: Additional output keys from unique_id, horizon and origin.
        aggregate: Reduce unique_id, horizon or both before computing losses.
            Combining series requires aligned dates. Combining leads needs
            complete horizons from one through the maximum. Collapsed keys
            cannot be grouped or weighted.
        reduction: Sum, mean, min, max (lower case), or a deterministic
            function mapping a numeric vector to a finite scalar. Applies
            separately to actual, prediction and any common reference in
            unique_id, origin, horizon order. Each origin stays separate.
        series_weight: Nonnegative priority per series.
        horizon_weight: Nonnegative lead priorities starting at lead one.
        baseline: Add the corresponding point forecast under benchmark.
        as_of: Include only groups of targets completely released strictly
            before this UTC cutoff.

    Returns:
        One row per model and requested group, with metric values, the
        callback row count n and original positive-weight count n_targets.

    Raises:
        ValueError: Invalid schedules, options, outputs or empty support.
    """
    functions = _metrics(metrics)
    keep, reducer = _axes(
        by, aggregate, reduction, series_weight, horizon_weight
    )
    frames, weights = _score_grid.prepare(
        (frame, *others), series_weight, horizon_weight, None
    )
    published = _published(frames, keep, as_of)
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            rows, values = _paired(published, weights)
            reduced = _reduce(rows, values, keep, reducer)
            paired = _benchmark(reduced, keep, baseline)
            score = functools.partial(_score, metrics=functions)
            return _score_grid.summarize(paired, by, score)
    except (FloatingPointError, OverflowError) as error:
        raise ValueError("Custom score exceeds numeric range") from error
