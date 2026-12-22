# SPDX-License-Identifier: SUL-1.0
"""Tunes model pipelines within the resolved history of each outer fold."""

from collections import abc
import dataclasses

from sklearn import base
from sklearn import model_selection

from falak_ml import dataset
from falak_ml import training
from falak_ml.cv import walkforward

_Grid = dict[str, abc.Sequence[object]] | list[dict[str, abc.Sequence[object]]]


@dataclasses.dataclass(frozen=True)
class Selection:
    """Records the inner validation results for one decision to refit.

    Attributes:
        fold: Outer fold identifier, or None for the final fit.
        inner_folds: Number of usable inner folds.
        inner_predictions: Number of scored inner rows per candidate.
        scores: Pooled validation losses in ParameterGrid iteration order.
        winner: Zero-based index of the first minimum in scores.
        parameters: Parameter settings for that candidate.
    """

    fold: int | None
    inner_folds: int
    inner_predictions: int
    scores: tuple[float, ...]
    winner: int
    parameters: dict[str, object]


@dataclasses.dataclass(frozen=True)
class NestedResult:
    """Separates outer test outcomes from the inner selection records.

    Attributes:
        evaluation: Held-out predictions of the complete tuning procedure.
        selections: One search record per scored outer fold, in time order.
    """

    evaluation: training.Evaluation
    selections: tuple[Selection, ...]


@dataclasses.dataclass(frozen=True)
class _Search:
    """Keeps candidate generation and scoring identical at every refit."""

    model: base.BaseEstimator
    grid: model_selection.ParameterGrid
    task: str
    train_days: int
    test_days: int
    embargo_days: int

    def _candidate(self, parameters: dict[str, object]) -> base.BaseEstimator:
        # Replacing a pipeline step and setting its parameters can mutate
        # the replacement. Clone estimator-valued grid entries as well.
        return base.clone(self.model).set_params(
            **base.clone(parameters, safe=False)
        )

    def choose(
        self, history: dataset.Dataset, fold: int | None
    ) -> tuple[base.BaseEstimator, Selection]:
        """Scores each candidate on exactly the same historical windows."""
        scores = []
        winner = 0
        settings = None
        for parameters in self.grid:
            result = training.evaluate(
                history,
                model=self._candidate(parameters),
                task=self.task,
                train_days=self.train_days,
                test_days=self.test_days,
                embargo_days=self.embargo_days,
            )
            if not scores or result.score < scores[winner]:
                winner = len(scores)
                settings = parameters
            scores.append(result.score)
        if settings is None:
            raise ValueError("Provide at least one candidate in param_grid")
        record = Selection(
            fold,
            result.folds,
            len(result.predictions),
            tuple(scores),
            winner,
            settings,
        )
        return self._candidate(settings), record


# These two entry points share training's validation and scoring internals.
# pylint: disable=protected-access
def nested_search(
    data: dataset.Dataset,
    *,
    param_grid: _Grid,
    model: base.BaseEstimator | None = None,
    task: str = "binary",
    train_days: int = 28,
    test_days: int = 7,
    inner_train_days: int = 14,
    inner_test_days: int = 7,
    embargo_days: int = 0,
) -> NestedResult:
    """Evaluates a grid search with two levels of expanding time splits.

    In each outer fold, only resolved training rows enter the search. Each
    candidate starts from a fresh clone in every inner fold. The first
    candidate with minimum pooled Brier score or mean absolute error is
    refit on the whole eligible outer training set and tested once.

    Args:
        data: Chronological labeled history.
        param_grid: scikit-learn ParameterGrid specification, fixed in advance.
        model: Cloneable estimator or pipeline. Defaults to a linear pipeline.
        task: "binary" or "regression".
        train_days: Minimum initial outer history in 24-hour days.
        test_days: Width and step of outer test windows.
        inner_train_days: Minimum history before inner validation begins.
        inner_test_days: Width and step of inner validation windows.
        embargo_days: Gap before each test window at both levels.

    Returns:
        Outer evaluation and the per-fold candidate scores and choices.

    Raises:
        ValueError: Invalid input or an unusable outer or inner search.
            A failing candidate aborts the search.
    """
    model, target = training._prepare(data, task, model)
    search = _Search(
        model,
        model_selection.ParameterGrid(param_grid),
        task,
        inner_train_days,
        inner_test_days,
        embargo_days,
    )
    selections = []

    def select(fold: walkforward.FoldSplit) -> base.BaseEstimator:
        # Purged rows can leave holes anywhere in the outer training history.
        rows = list(fold.train_indices)
        history = dataclasses.replace(
            data,
            x=data.x[rows],
            y=target[rows],
            decision_times=tuple(data.decision_times[i] for i in rows),
            available_at=tuple(data.available_at[i] for i in rows),
            label_ends=tuple(data.label_ends[i] for i in rows),
            feature_times=(
                tuple(data.feature_times[i] for i in rows)
                if data.feature_times
                else ()
            ),
        )
        winner, record = search.choose(history, fold.fold_id)
        selections.append(record)
        return winner

    evaluation = training._walk_forward(
        data,
        target,
        task,
        model,
        train_days,
        test_days,
        embargo_days,
        select=select,
    )
    return NestedResult(evaluation, tuple(selections))


def tune_and_refit(
    data: dataset.Dataset,
    *,
    param_grid: _Grid,
    model: base.BaseEstimator | None = None,
    task: str = "binary",
    inner_train_days: int = 14,
    inner_test_days: int = 7,
    embargo_days: int = 0,
) -> tuple[training.FittedModel, Selection]:
    """Repeats the selection rule and fits its winner on resolved history.

    Args:
        data: Complete labeled development history, excluding any holdout.
        param_grid: Same predeclared search space used for nested evaluation.
        model: Same estimator or pipeline used for nested evaluation.
        task: "binary" or "regression".
        inner_train_days: Minimum history before inner validation begins.
        inner_test_days: Width and step of inner validation windows.
        embargo_days: Gap before each inner validation window.

    Returns:
        Fitted model for subsequent decisions and its selection record.
        The selection scores are tuning diagnostics, not test estimates.

    Raises:
        ValueError: Invalid history, model, settings or validation results.
    """
    model, _ = training._prepare(data, task, model)
    search = _Search(
        model,
        model_selection.ParameterGrid(param_grid),
        task,
        inner_train_days,
        inner_test_days,
        embargo_days,
    )
    winner, record = search.choose(data, None)
    return training.refit(data, model=winner, task=task), record
