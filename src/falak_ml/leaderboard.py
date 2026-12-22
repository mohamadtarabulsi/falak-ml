# SPDX-License-Identifier: SUL-1.0
"""Ranks estimators on a shared history with paired baseline comparisons."""

from collections import abc
import dataclasses

from sklearn import base

from falak_ml import comparison
from falak_ml import dataset
from falak_ml import training


@dataclasses.dataclass(frozen=True)
class Entry:
    """One candidate scored on held-out observations.

    Attributes:
        name: User-supplied identifier or built-in model name.
        evaluation: Predictions and scores, retaining the fold constants.
        gap: Candidate loss minus the chosen baseline loss and its interval.
    """

    name: str
    evaluation: training.Evaluation
    gap: comparison.PairedComparison


def _feature_baseline(
    data: dataset.Dataset, result: training.Evaluation, column: int, task: str
) -> training.Evaluation:
    """Aligns a known-at-decision forecast to the exact test observations."""
    predictions = tuple(
        dataclasses.replace(row, prediction=float(data.x[row.row, column]))
        for row in result.predictions
    )
    return dataclasses.replace(
        result,
        predictions=predictions,
        score=training.score(predictions, task),
        model_fingerprint=None,
    )


def evaluate(
    data: dataset.Dataset,
    *,
    task: str = "regression",
    train_days: int = 28,
    test_days: int = 7,
    embargo_days: int = 0,
    block_size: int = 7,
    models: abc.Mapping[str, base.BaseEstimator] | None = None,
    baseline: str | None = None,
) -> tuple[Entry, ...]:
    """Fits each estimator on the same expanding windows and ranks by loss.

    Args:
        data: Chronological labeled observations.
        task: Regression for absolute error or binary for Brier score.
        train_days: Initial training window in 24-hour days.
        test_days: Test window and refit stride in days.
        embargo_days: Additional gap between training and testing.
        block_size: Number of distinct decision times per bootstrap block.
        models: Named cloneable estimators. Defaults to linear and forest.
        baseline: An input column containing forecasts, such as lag_7.
            By default, use the training median or binary prevalence per fold.

    Returns:
        Entries sorted by increasing pooled loss and then name. The intervals
        compare individual models with the baseline, without adjustment for
        choosing the best model.

    Raises:
        ValueError: Invalid settings, unknown baseline, unavailable features,
            invalid forecasts, or fewer than two blocks of test times.
    """
    if models is None:
        models = {
            kind: training.make_model(task=task, kind=kind)
            for kind in ("linear", "forest")
        }
    if not models or any(
        not isinstance(name, str) or not name.strip() or model is None
        for name, model in models.items()
    ):
        raise ValueError("Supply at least one named estimator.")
    if baseline is not None and baseline not in data.features:
        raise ValueError(f"Unknown baseline feature: {baseline!r}")
    entries = []
    benchmark = None
    for name, model in models.items():
        result = training.evaluate(
            data,
            model=model,
            task=task,
            train_days=train_days,
            test_days=test_days,
            embargo_days=embargo_days,
        )
        if baseline is not None and benchmark is None:
            benchmark = _feature_baseline(
                data, result, data.features.index(baseline), task
            )
        gap = comparison.paired(result, benchmark, block_size=block_size)
        entries.append(Entry(name, result, gap))
    return tuple(sorted(entries, key=lambda e: (e.evaluation.score, e.name)))
