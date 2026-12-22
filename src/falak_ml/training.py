# SPDX-License-Identifier: SUL-1.0
"""Fits scikit-learn models on expanding windows of resolved outcomes."""

from collections import abc
import dataclasses
import datetime
import math
import statistics

import numpy as np
from numpy import typing as npt
from sklearn import base

from falak_ml import _estimators
from falak_ml import _fingerprint
from falak_ml import dataset
from falak_ml import monitoring
from falak_ml import schema as feature_schema
from falak_ml.cv import intervals
from falak_ml.cv import walkforward

_Array = npt.NDArray[np.float64]
make_model = _estimators.make_model


@dataclasses.dataclass(frozen=True)
class Prediction:
    """One held-out prediction.

    Attributes:
        fold: Zero-based test window number, including skipped windows.
        row: Zero-based observation index, excluding the header.
        decision_time: Timestamp in UTC.
        actual: Observed numeric outcome.
        prediction: Probability of class 1 or predicted regression value.
        reference: Constant forecast estimated from the fold's training labels.
    """

    fold: int
    row: int
    decision_time: datetime.datetime
    actual: float
    prediction: float
    reference: float | None = None


@dataclasses.dataclass(frozen=True)
class Evaluation:
    """Pooled results with equal weights for all test observations.

    Attributes:
        predictions: Individual results in test order.
        folds: Number of nonempty folds scored.
        metric: Name of the loss function.
        score: Mean loss across predictions.
        dataset_fingerprint: Digest of the selected history, when available.
        model_fingerprint: Digest of the unfitted estimator, when available.
        reference_score: Pooled loss of the training-only constant forecasts.
    """

    predictions: tuple[Prediction, ...]
    folds: int
    metric: str
    score: float
    dataset_fingerprint: str | None = None
    model_fingerprint: str | None = None
    reference_score: float | None = None


def _prepare(
    data: dataset.Dataset, task: str, model: base.BaseEstimator | None
) -> tuple[base.BaseEstimator, _Array]:
    """Checks the dataset and returns a compatible estimator and targets."""
    _estimators.check_task(task)
    _estimators.check_inputs(data)
    target = _estimators.targets(data)
    if model is None:
        model = make_model(task=task)
    _estimators.check_estimator(model, task, target)
    dataset.check_target_leakage(data)
    return model, target


def _days(value: int) -> datetime.timedelta:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not 0 <= value <= datetime.date.max.toordinal()
    ):
        raise ValueError("Window lengths must be whole days in calendar range")
    return datetime.timedelta(days=value)


def split_folds(
    data: dataset.Dataset,
    *,
    train_days: int = 28,
    test_days: int = 7,
    embargo_days: int = 0,
) -> abc.Iterator[walkforward.FoldSplit]:
    """Reconstructs the exact expanding windows used by evaluate.

    Args:
        data: Observations with decision times and outcome intervals.
        train_days: Minimum initial window in whole days.
        test_days: Width and step of the test window.
        embargo_days: Gap before each test window.

    Returns:
        An iterator over nonempty, purged splits.
    """
    window = _days(test_days)
    splitter = walkforward.WalkForwardSplitter(
        train_window=_days(train_days),
        test_window=window,
        step=window,
        embargo=_days(embargo_days),
        mode="expanding",
    )
    return splitter.split(data.decision_times, label_ends=data.label_ends)


def _constant(labels: _Array, task: str) -> float:
    """Minimizes in-sample Brier loss or absolute error over constants."""
    if task == "binary":
        return int(np.count_nonzero(labels)) / len(labels)
    left, right = (len(labels) - 1) // 2, len(labels) // 2
    ordered = np.partition(labels, (left, right))
    # Adding the two central observations first can overflow.
    return statistics.mean((float(ordered[left]), float(ordered[right])))


def score(
    rows: abc.Sequence[Prediction], task: str, *, reference: bool = False
) -> float:
    """Computes the observation-weighted Brier score or mean absolute error.

    Args:
        rows: Nonempty sequence of held-out predictions.
        task: "binary" or "regression".
        reference: Score the training-only constant forecasts instead.

    Returns:
        Mean loss per observation.

    Raises:
        ValueError: Unknown task or invalid predictions, labels or loss.
    """
    _estimators.check_task(task)
    if not rows:
        raise ValueError("Expected at least one prediction")

    def loss(row: Prediction) -> float:
        estimate = row.reference if reference else row.prediction
        if estimate is None:
            raise ValueError("Missing prediction or reference forecast")
        # Subtraction on unsigned NumPy scalars can wrap before scoring.
        error = float(estimate) - float(row.actual)
        if task == "binary":
            if row.actual not in (0, 1) or not 0 <= estimate <= 1:
                raise ValueError("Expected binary labels and probabilities")
            return error**2
        return abs(error)

    losses = map(loss, rows)
    # A sum of finite absolute errors can exceed the float range even
    # when the mean fits. mean accumulates exact ratios before dividing.
    result = statistics.mean(losses)
    if not math.isfinite(result):
        raise ValueError("Nonfinite evaluation score")
    return result


def evaluate(
    data: dataset.Dataset,
    *,
    model: base.BaseEstimator | None = None,
    task: str = "binary",
    train_days: int = 28,
    test_days: int = 7,
    embargo_days: int = 0,
) -> Evaluation:
    """Scores predictions from expanding walk-forward splits.

    Args:
        data: Labeled observations in chronological order.
        model: Cloneable scikit-learn estimator. Defaults to a linear pipeline.
        task: "binary" for 0/1 targets or "regression" for numeric targets.
        train_days: Positive initial training width in 24-hour days.
        test_days: Positive test width and step in 24-hour days.
        embargo_days: Nonnegative gap between training and test decisions.

    Returns:
        Held-out predictions and pooled losses. Each fold also predicts its
        training prevalence (binary) or training median (regression), after
        removing purged and embargoed rows.

    Raises:
        ValueError: Invalid data, settings, model or output, no usable folds,
            or a binary training fold without both classes.
    """
    model, target = _prepare(data, task, model)
    return _walk_forward(
        data, target, task, model, train_days, test_days, embargo_days
    )


def _walk_forward(
    data: dataset.Dataset,
    target: _Array,
    task: str,
    model: base.BaseEstimator,
    train_days: int,
    test_days: int,
    embargo_days: int,
    *,
    select: (
        abc.Callable[[walkforward.FoldSplit], base.BaseEstimator] | None
    ) = None,
) -> Evaluation:
    """Shares the full outer scoring path with nested model selection."""
    rows = []
    count = 0
    for fold in split_folds(
        data,
        train_days=train_days,
        test_days=test_days,
        embargo_days=embargo_days,
    ):
        train, test = list(fold.train_indices), list(fold.test_indices)
        fitted = _estimators.fit(
            model if select is None else select(fold),
            task,
            data.x[train],
            target[train],
            f"Fold {fold.fold_id}",
        )
        reference = _constant(target[train], task)
        values = _estimators.predict_times(fitted, task, data, test)
        for index, value in zip(test, values, strict=True):
            rows.append(
                Prediction(
                    fold.fold_id,
                    index,
                    intervals.utc(data.decision_times[index]),
                    float(target[index]),
                    float(value),
                    reference,
                )
            )
        count += 1
    if not rows:
        raise ValueError("No usable folds. Check time span and window lengths.")
    metric = "Brier score" if task == "binary" else "Mean absolute error"
    # Extended-precision arrays can contain platform-specific padding.
    fingerprint = None
    if max(data.x.dtype.itemsize, target.dtype.itemsize) <= 8:
        fingerprint = _fingerprint.describe(data)["sha256"]
    return Evaluation(
        tuple(rows),
        count,
        metric,
        score(rows, task),
        dataset_fingerprint=fingerprint,
        # Fold-specific models cannot identify one evaluated refit candidate.
        model_fingerprint=(
            _estimators.model_fingerprint(model) if select is None else None
        ),
        reference_score=score(rows, task, reference=True),
    )


@dataclasses.dataclass(frozen=True)
class FittedModel:
    """A full-history fit reserved for later decisions.

    Attributes:
        model: Fitted estimator, including any preprocessing.
        features: Ordered input column names.
        task: "binary" or "regression".
        last_label_end: Latest outcome used to fit the model, in UTC.
        schema: Required source, version, units and ranges, when configured.
        baseline: Training distributions and optional held-out performance.
    """

    model: base.BaseEstimator
    features: tuple[str, ...]
    task: str
    last_label_end: datetime.datetime
    schema: feature_schema.FeatureSchema | None = None
    baseline: monitoring.Baseline | None = None

    def predict(
        self, data: dataset.Dataset, *, allow_extrapolation: bool = False
    ) -> _Array:
        """Predicts for decisions strictly after the training outcomes.

        Args:
            data: New observations with the same ordered features.
            allow_extrapolation: Skip the fivefold magnitude guard for data
                without a schema, for example to measure a suspected shift.
                Explicit schema bounds always apply.

        Returns:
            Positive probabilities or predictions, one per observation.

        Raises:
            ValueError: Invalid inputs, schema, timestamps or predictions.
        """
        _estimators.check_inputs(data)
        if data.features != self.features:
            raise ValueError("Feature names and order must match training")
        if data.schema != self.schema:
            raise ValueError("Feature schema must match training")
        if intervals.utc(data.decision_times[0]) <= self.last_label_end:
            raise ValueError(
                "Decisions must be after " + self.last_label_end.isoformat()
            )
        if self.schema is None and self.baseline and not allow_extrapolation:
            # Plain CSV has no units. Stop gross scale changes while allowing
            # ordinary extrapolation beyond the observed sample extrema.
            for index, reference in enumerate(self.baseline.distributions):
                limit = max(abs(reference.knots[0]), abs(reference.knots[-1]))
                column = data.x[:, index]
                largest = max(
                    abs(float(column.min())), abs(float(column.max()))
                )
                if largest > 5 * limit:
                    raise ValueError(
                        f"Check units for {self.features[index]}: magnitude "
                        "exceeds five times the training maximum. "
                        "Define a schema to specify the valid range."
                    )
        return _estimators.predict_times(
            self.model, self.task, data, range(len(data.x))
        )


def refit(
    data: dataset.Dataset,
    *,
    model: base.BaseEstimator | None = None,
    task: str = "binary",
    evaluation: Evaluation | None = None,
) -> FittedModel:
    """Fits one fresh estimator on all labeled rows for subsequent use.

    Args:
        data: Complete history whose outcomes are now known.
        model: Cloneable scikit-learn estimator, defaulting to a linear model.
        task: "binary" for 0/1 targets or "regression" for numeric targets.
        evaluation: Held-out results for this model and history, if available.

    Returns:
        A fitted model with the training schema and inclusive outcome cutoff.

    Raises:
        ValueError: Invalid inputs or an evaluation whose model and data
            cannot be matched to this fit.
    """
    model, target = _prepare(data, task, model)
    if evaluation is not None:
        if (
            not evaluation.model_fingerprint
            or not evaluation.dataset_fingerprint
        ):
            raise ValueError("Evaluation lacks a model or dataset fingerprint")
        if evaluation.model_fingerprint != _estimators.model_fingerprint(model):
            raise ValueError("Evaluation model does not match refit model")
    labels = intervals.labels(data.decision_times, label_ends=data.label_ends)
    baseline = monitoring.snapshot(data, task=task, evaluation=evaluation)
    fitted = _estimators.fit(model, task, data.x.copy(), target.copy(), "Refit")
    return FittedModel(
        fitted,
        data.features,
        task,
        max(labels.label_ends),
        data.schema,
        baseline,
    )
