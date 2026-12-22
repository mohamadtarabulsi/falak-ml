# SPDX-License-Identifier: SUL-1.0
"""Compares later observations and resolved outcomes to a fixed baseline."""

import dataclasses
import datetime
import math
import statistics
import sys
import typing

import numpy as np
from numpy import typing as npt

from falak_ml import _alerts
from falak_ml import _arrays
from falak_ml import _drift
from falak_ml import _fingerprint
from falak_ml import dataset
from falak_ml.cv import intervals

if typing.TYPE_CHECKING:
    from falak_ml import schema
    from falak_ml import training

_Array = npt.NDArray[np.float64]


def _metric(task: str) -> str:
    if task == "binary":
        return "Brier score"
    if task == "regression":
        return "Mean absolute error"
    raise ValueError("Choose binary or regression")


@dataclasses.dataclass(frozen=True)
class Thresholds:
    """Limits applied independently to each monitored quantity.

    Attributes:
        max_drift: Largest tolerated absolute difference in cumulative
            proportions, between zero and one.
        max_loss: Optional upper bound on mean loss.
        max_loss_increase: Optional maximum rise above held-out mean loss.
        min_samples: Minimum count on each side of a comparison.
        max_target_drift: Optional cumulative proportion gap for outcomes.
        max_loss_drift: Optional cumulative proportion gap for per-row losses.
        max_abs_bias: Optional bound on the magnitude of mean signed error.
    """

    max_drift: float = 0.2
    max_loss: float | None = None
    max_loss_increase: float | None = None
    min_samples: int = 30
    max_target_drift: float | None = None
    max_loss_drift: float | None = None
    max_abs_bias: float | None = None

    def __post_init__(self) -> None:
        limits = [self.max_drift]
        for value in (
            self.max_loss,
            self.max_loss_increase,
            self.max_abs_bias,
            self.max_target_drift,
            self.max_loss_drift,
        ):
            if value is not None:
                limits.append(value)
        for limit in limits:
            if (
                not isinstance(limit, (float, int))
                or isinstance(limit, bool)
                or not 0 <= limit <= sys.float_info.max
            ):
                raise ValueError("Limits must be finite and nonnegative")
        for name in ("max_drift", "max_target_drift", "max_loss_drift"):
            limit = getattr(self, name)
            if limit is not None and limit > 1:
                raise ValueError(f"{name} must be at most 1")
        if (
            not isinstance(self.min_samples, int)
            or isinstance(self.min_samples, bool)
            or self.min_samples < 1
        ):
            raise ValueError("min_samples must be a positive integer")


@dataclasses.dataclass(frozen=True)
class Baseline:
    """Reference snapshot built by snapshot() from historical rows.

    Attributes:
        features: Ordered feature names.
        target: Outcome column, if labeled.
        task: Binary classification or regression.
        cutoff: Last reference decision or label end, in UTC.
        count: Number of reference observations.
        distributions: One bounded rank summary per feature.
        predictions: Rank summary of held-out predictions, if supplied.
        loss: Mean held-out loss, if supplied.
        schema: Optional feature definitions used by the reference data.
        targets: Rank summary of the reference outcomes, if labeled.
        losses: Rank summary of the individual held-out losses, if supplied.
    """

    features: tuple[str, ...]
    target: str | None
    task: str
    cutoff: datetime.datetime
    count: int
    distributions: tuple[_drift.Distribution, ...]
    predictions: _drift.Distribution | None
    loss: float | None
    schema: "schema.FeatureSchema | None" = None
    targets: _drift.Distribution | None = None
    losses: _drift.Distribution | None = None


@dataclasses.dataclass(frozen=True)
class Report:
    """Drift and loss checks for one batch.

    Attributes:
        status: "alert", "insufficient_data" or "ok", in priority order.
        alerts: Names of measures above their limits.
        insufficient: Measures with too few samples for a decision.
        cutoff: Last instant included in the baseline.
        as_of: Inclusive UTC observation and outcome boundary.
        reference_count: Number of reference observations.
        reference_predictions: Number of held-out predictions.
        observations: Number of new decisions.
        resolved: Number of labels known by as_of.
        pending: Number of labels due after as_of. Zero for unlabeled input.
        feature_drift: Pairs of feature name and cumulative proportion gap.
        prediction_drift: Gap for predictions if available on both sides.
        metric: Name of the loss function.
        reference_loss: Held-out mean loss, if available.
        loss: Mean loss on resolved rows with predictions, if any.
        loss_increase: Signed difference between loss and reference_loss.
        thresholds: Limits applied to this batch.
        target_drift: Gap between reference and resolved outcome distributions.
        loss_drift: Gap between held-out and current per-row loss distributions.
        bias: Mean prediction minus outcome on resolved rows.
    """

    status: str
    alerts: tuple[str, ...]
    insufficient: tuple[str, ...]
    cutoff: datetime.datetime
    as_of: datetime.datetime
    reference_count: int
    reference_predictions: int
    observations: int
    resolved: int
    pending: int
    feature_drift: tuple[tuple[str, float], ...]
    prediction_drift: float | None
    metric: str
    reference_loss: float | None
    loss: float | None
    loss_increase: float | None
    thresholds: Thresholds
    target_drift: float | None = None
    loss_drift: float | None = None
    bias: float | None = None

    def to_dict(self) -> dict[str, typing.Any]:
        """Returns JSON-compatible data with ISO times and named features."""
        result = dataclasses.asdict(self)
        result.update(
            cutoff=self.cutoff.isoformat(),
            as_of=self.as_of.isoformat(),
            feature_drift=dict(self.feature_drift),
            alerts=list(self.alerts),
            insufficient=list(self.insufficient),
        )
        return result


def _outputs(values: npt.ArrayLike, count: int, task: str) -> _Array:
    outputs = _arrays.numeric(values, (count,), "predictions")
    if task == "binary" and ((outputs < 0) | (outputs > 1)).any():
        raise ValueError("Expected probabilities between zero and one")
    return outputs


def _targets(values: _Array, task: str) -> _Array:
    targets = _arrays.numeric(values, (len(values),), "outcomes")
    if task == "binary" and not np.isin(targets, (0, 1)).all():
        raise ValueError("Binary outcomes must be 0 or 1")
    return targets


def _performance(
    actual: _Array, predicted: _Array, task: str
) -> tuple[_Array, float, float]:
    """Returns individual losses, mean loss and signed mean error."""
    errors = [float(out) - float(obs) for out, obs in zip(predicted, actual)]
    losses = [error**2 if task == "binary" else abs(error) for error in errors]
    # Accumulating exact ratios avoids overflow in a sum of large losses.
    result = statistics.mean(losses)
    if not math.isfinite(result):
        raise ValueError("Nonfinite loss")
    return np.asarray(losses), result, statistics.mean(errors)


def _held_out(
    data: dataset.Dataset, task: str, evaluation: "training.Evaluation"
) -> tuple[_drift.Distribution, float, _drift.Distribution]:
    rows = evaluation.predictions
    if data.y is None or not rows or evaluation.metric != _metric(task):
        raise ValueError("Expected a held-out evaluation for the same task")
    if (
        evaluation.dataset_fingerprint is not None
        and evaluation.dataset_fingerprint
        != _fingerprint.describe(data)["sha256"]
    ):
        raise ValueError("Evaluation dataset does not match reference rows")
    indices = []
    for row in rows:
        if (
            not 0 <= row.row < len(data.y)
            or (indices and row.row <= indices[-1])
            or intervals.utc(row.decision_time)
            != intervals.utc(data.decision_times[row.row])
            or row.actual != data.y[row.row]
        ):
            raise ValueError("Evaluation rows must match reference data")
        indices.append(row.row)
    outputs = _outputs([row.prediction for row in rows], len(rows), task)
    losses, score, _ = _performance(data.y[indices], outputs, task)
    if score != evaluation.score:
        raise ValueError("Held-out score does not match predictions")
    return _drift.summarize(outputs), score, _drift.summarize(losses)


def snapshot(
    data: dataset.Dataset,
    *,
    task: str = "binary",
    evaluation: "training.Evaluation | None" = None,
) -> Baseline:
    """Summarizes a fixed reference period and optional held-out predictions.

    Args:
        data: Historical observations. All supplied outcomes must be known.
        task: "binary" for 0/1 outcomes or "regression" for numeric outcomes.
        evaluation: Walk-forward results computed on these same rows.
            Enables comparisons to historical predictions and losses.

    Returns:
        A fixed snapshot with at most 101 values per distribution.

    Raises:
        ValueError: Invalid data, task or mismatched evaluation.
    """
    _metric(task)
    values, ends = _drift.validate(data)
    targets = None
    if data.y is not None:
        targets = _drift.summarize(_targets(data.y, task))
    predictions = loss = losses = None
    if evaluation is not None:
        predictions, loss, losses = _held_out(data, task, evaluation)
    return Baseline(
        features=tuple(data.features),
        target=data.target,
        task=task,
        cutoff=max(ends) if ends else intervals.utc(data.decision_times[-1]),
        count=len(values),
        distributions=tuple(_drift.summarize(column) for column in values.T),
        predictions=predictions,
        loss=loss,
        schema=data.schema,
        targets=targets,
        losses=losses,
    )


def _window(
    baseline: Baseline,
    data: dataset.Dataset,
    as_of: datetime.datetime | None,
    thresholds: Thresholds,
) -> tuple[_Array, tuple[datetime.datetime, ...], datetime.datetime]:
    """Rejects overlapping or future decisions before scoring a batch."""
    values, ends = _drift.validate(data)
    if (
        tuple(data.features) != baseline.features
        or data.schema != baseline.schema
    ):
        raise ValueError("Feature names, order and schema must match")
    if ends and baseline.target is not None and baseline.target != data.target:
        raise ValueError("Target must match the reference")
    if thresholds.max_loss_increase is not None and baseline.loss is None:
        raise ValueError("Loss increase requires a held-out evaluation")
    if thresholds.max_loss_drift is not None and baseline.losses is None:
        raise ValueError("Loss drift requires a held-out evaluation")
    if thresholds.max_target_drift is not None and baseline.targets is None:
        raise ValueError("Target drift requires a labeled reference")
    if intervals.utc(data.decision_times[0]) <= baseline.cutoff:
        raise ValueError("Decisions must be strictly after the baseline cutoff")
    last = intervals.utc(data.decision_times[-1])
    instant = last if as_of is None else intervals.utc(as_of)
    if last > instant:
        raise ValueError("Batch contains decisions after as_of")
    return values, ends, instant


def compare(
    baseline: Baseline,
    data: dataset.Dataset,
    *,
    predictions: npt.ArrayLike | None = None,
    as_of: datetime.datetime | None = None,
    thresholds: Thresholds = Thresholds(),
) -> Report:
    """Checks one later batch against a fixed reference.

    Args:
        baseline: Reference from snapshot().
        data: Later decisions in time order with the same feature schema.
            Labels are optional. If present, each needs a resolution time.
        predictions: One prediction per decision in input order. Use the
            probability of class 1 for binary tasks.
        as_of: Aware observation cutoff. Defaults to the last new decision.
            Only labels ending at or before this instant enter outcome checks.
        thresholds: Upper bounds and sample size required to issue alerts.

    Returns:
        Metrics and checks for the batch, including any insufficient counts.

    Raises:
        ValueError: Invalid data or predictions, incompatible schema, overlap
            with reference data, future decisions or missing reference
            statistics for a requested comparison.
    """
    values, ends, instant = _window(baseline, data, as_of, thresholds)
    gaps = tuple(
        (name, distribution.distance(column))
        for name, distribution, column in zip(
            baseline.features, baseline.distributions, values.T, strict=True
        )
    )
    known = [index for index, end in enumerate(ends) if end <= instant]
    targets = (
        _targets(data.y[known], baseline.task)
        if known and data.y is not None
        else None
    )
    reference = baseline.predictions
    prediction_drift = loss = increase = bias = loss_drift = None
    target_drift = None
    if targets is not None and baseline.targets is not None:
        target_drift = baseline.targets.distance(targets)
    if predictions is not None:
        outputs = _outputs(predictions, len(values), baseline.task)
        if reference is not None:
            prediction_drift = reference.distance(outputs)
        if targets is not None:
            losses, loss, bias = _performance(
                targets, outputs[known], baseline.task
            )
            if baseline.losses is not None:
                loss_drift = baseline.losses.distance(losses)
            if baseline.loss is not None:
                increase = loss - baseline.loss

    report = Report(
        status="ok",
        alerts=(),
        insufficient=(),
        cutoff=baseline.cutoff,
        as_of=instant,
        reference_count=baseline.count,
        reference_predictions=reference.count if reference else 0,
        observations=len(values),
        resolved=len(known),
        pending=len(ends) - len(known),
        feature_drift=gaps,
        prediction_drift=prediction_drift,
        metric=_metric(baseline.task),
        reference_loss=baseline.loss,
        loss=loss,
        loss_increase=increase,
        thresholds=thresholds,
        target_drift=target_drift,
        loss_drift=loss_drift,
        bias=bias,
    )
    return _alerts.evaluate(report)
