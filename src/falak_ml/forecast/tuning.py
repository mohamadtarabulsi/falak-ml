# SPDX-License-Identifier: SUL-1.0
"""Model searches with a chronological holdout and release cutoff."""

from collections import abc
import dataclasses
from typing import Any

import pandas as pd
from sklearn import model_selection

from falak_ml.forecast import _budget
from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _lead_weights
from falak_ml.forecast import _objective
from falak_ml.forecast import _output
from falak_ml.forecast import _seasonal_search
from falak_ml.forecast import _tuning_loss
from falak_ml.forecast import _tuning_study
from falak_ml.forecast import _tuning_trials
from falak_ml.forecast import _types
from falak_ml.forecast import _validation
from falak_ml.forecast import panel
from falak_ml.forecast.data import DataSource
from falak_ml.forecast import runner

_Parameters = dict[str, dict[str, Any]]


@dataclasses.dataclass(frozen=True, eq=False)
class TuningResult:
    """Model selection and performance on later forecast origins.

    Attributes:
        best_model: Name of the winning candidate.
        best: Single-entry mapping for predict, run or backtest.
        cutoff: First held-out origin. Only outcomes released strictly
            before this instant contributed to candidate rankings.
        failures: One row per skipped candidate with stage and message.
        search: Candidate counts and timing when a search budget was supplied.
        validation: Scores of every candidate on eligible validation rows.
        holdout: Scores of the chosen model on all reserved origins.
        predictions: Held-out predictions with actuals and training cutoffs.
        parameters: Factory arguments from grid or sampled search parameters
            by trial name. Empty for a plain mapping or default candidates.
    """

    best_model: str
    best: dict[str, _types.Forecaster]
    cutoff: pd.Timestamp
    validation: pd.DataFrame
    holdout: pd.DataFrame
    predictions: pd.DataFrame
    parameters: _Parameters = dataclasses.field(default_factory=dict)
    search: _budget.SearchReport | None = None
    failures: pd.DataFrame = dataclasses.field(
        default_factory=lambda: errors.report(None)
    )

    @property
    def best_params(self) -> dict[str, Any]:
        """Returns the winning settings when recorded."""
        return self.parameters.get(self.best_model, {}).copy()


class _Grid(dict[str, _types.Forecaster]):
    """Remembers each configuration while its original model is in the grid."""

    def __init__(self, factory: _types.Factory, parameters: _Parameters):
        super().__init__(
            (name, factory(**options)) for name, options in parameters.items()
        )
        self._original = self.copy()
        self._parameters = parameters

    def settings(self) -> _Parameters:
        return {
            name: self._parameters[name].copy()
            for name, model in self.items()
            if model is self._original.get(name)
        }


def grid(
    factory: _types.Factory, **parameters: abc.Sequence[Any]
) -> dict[str, _types.Forecaster]:
    """Builds a named model for each combination of factory arguments.

    Args:
        factory: Callable such as regression that returns a forecaster.
        **parameters: Nonempty sequences of choices for each named argument.

    Returns:
        Mapping accepted by tune or run. Trial numbers follow scikit-learn's
        ParameterGrid order, with parameter names in alphabetical order.
    """
    settings = {
        f"trial-{index}": configuration
        for index, configuration in enumerate(
            model_selection.ParameterGrid(parameters), start=1
        )
    }
    return _Grid(factory, settings)


def _search(
    validate: abc.Callable,
    suggest: abc.Callable,
    trials: int,
    seed: int,
    objective: _objective.Objective | _tuning_loss.FoldLoss,
    budget: _budget.Budget,
    *,
    failures=None,
    portfolio=False,
    sampler_factory=None,
    on_trial=None,
    persistence=None,
) -> tuple[pd.DataFrame, dict[str, _types.Forecaster], _Parameters]:
    """Feeds one released validation score per trial to a seeded sampler."""
    sampler = _tuning_trials.open_sampler(
        suggest,
        trials,
        seed,
        objective.keys,
        portfolio=portfolio,
        sampler_factory=sampler_factory,
        on_trial=on_trial,
        persistence=persistence,
    )
    models = {}
    parameters = {}
    scores = []
    budget.start()
    for index in range(1, trials + 1):
        slot, trial, replay = sampler.draw(index - 1)
        name = f"trial-{index}"
        lineup = {name: sampler.propose(slot, trial)}
        try:
            row = (
                validate(lineup)
                if failures is None
                else errors.capture(validate, lineup)
            )
        except errors.EstimatorFailure as error:
            # The winner of an earlier search must not fail now.
            skipped = failures if replay is None else None
            stop = budget.lost(name, error, skipped, len(scores), trials)
            if replay is None:
                sampler.record(slot, trial, name)
            if stop:
                break
            continue
        if replay is not None:
            _tuning_study.confirm(replay, trial, row, objective.keys)
        else:
            sampler.record(slot, trial, name, row)
        if portfolio:
            row = row.assign(family=sampler.families[slot])
        models.update(lineup)
        parameters[name] = trial.params.copy()
        scores.append(row)
        if budget.finished(row, trials, skipped=len(failures or {})):
            break
    if not scores:
        raise errors.nobody("No model completed validation", failures)
    ranking = pd.concat(scores).sort_values(
        objective.keys, kind="stable", ignore_index=True
    )
    return ranking, models, parameters


def _check_source(suggest: Any, models: Any, trials: int, seed: int) -> None:
    """Take candidates from either a search or a mapping, never both."""
    if suggest is None and (trials != 10 or seed != 0):
        raise ValueError("trials and seed require suggest")
    if suggest is not None and (models is not None or not callable(suggest)):
        raise ValueError("Pass a callable suggest instead of models")


def _check_loss(loss: Any, objective: _objective.Objective) -> None:
    if not callable(loss):
        raise ValueError("loss must be callable")
    if objective != _objective.Objective():
        raise ValueError(
            "loss cannot be combined with metric, direction, "
            "direction_penalty or horizon_weight"
        )


def _start_apart(data: DataSource, **options: Any) -> bool:
    """Returns whether different first dates are all that is wrong."""
    try:
        panel.prepare(data, allow_unequal_starts=True, **options)
    except ValueError:
        return False
    return True


def _prepare(data: DataSource, **options: Any) -> panel.Panel:
    """Reads a panel, or names the search that takes different starts."""
    try:
        return panel.prepare(data, **options)
    except ValueError as error:
        if not _start_apart(data, **options):
            raise
        reason = str(error).rstrip(".")
        raise ValueError(
            f"{reason}. forecast.tune_predictor searches series that start on "
            "different dates."
        ) from error


def tune(
    data: DataSource,
    models: _types.Forecasters | None = None,
    *,
    horizon: int,
    windows: int,
    holdout: int,
    step: int | None = None,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    max_history: int | None = None,
    direction: bool = False,
    metric: _objective.Metric = "mae",
    direction_penalty: float | None = None,
    horizon_weight: abc.Sequence[float] | None = None,
    time_limit: float | None = None,
    patience: int | None = None,
    suggest: _types.Suggest | None = None,
    trials: int = 10,
    seed: int = 0,
    on_error: str = "raise",
    loss: abc.Callable[..., Any] | None = None,
    sampler_factory: _types.SamplerFactory | None = None,
    on_trial: _types.OnTrial | None = None,
    storage: Any = None,
    study_name: str | None = None,
    resume: bool = False,
) -> TuningResult:
    """Selects a single model, then refits it at each held-out origin.

    Args:
        data: A panel in the same format as run.
        models: Candidates from grid, a custom mapping, or the run defaults.
        horizon: Number of periods predicted from each origin.
        windows: Number of validation origins before the holdout.
        holdout: Number of later origins reserved for the selected model.
        step: Spacing between origins, defaulting to horizon.
        freq: Regular pandas frequency.
        known: Numeric covariates known before their use.
        time_limit: Soft search limit in seconds, checked after each candidate.
        patience: Stop after this many consecutive candidates without a
            strict validation improvement. Ties count as no improvement.
        max_history: Optional training window in periods.
        metric: Minimize "mae", "smape" in percentage points or "balanced"
            across five components. Pass Ranking for custom weights.
        horizon_weight: Nonnegative importance by lead, starting at 1.
        direction_penalty: Add this cost in metric units per wrong direction.
            Mutually exclusive with direction=True.
        direction: Minimize wrong directions, breaking ties by the value
            metric. Candidate order resolves remaining ties.
        suggest: Pass a trial callback instead of models. Random draws from
            auto_search and seasonal_search work without Optuna.
        trials: Number of sequential trials when using suggest.
        loss: Minimize the mean of loss(rows, train_df=history) across
            origins with released forecasts. Return a finite real scalar.
            Requires default metric and direction options and no lead weights.
        sampler_factory: Return a fresh Optuna sampler given a family name
            (None for a plain suggest) and the corresponding integer seed.
        storage: Optuna storage URL or object. Requires study_name.
        study_name: Run identifier, suffixed with ::family for auto_search.
        resume: Reuse compatible studies. One evaluation per returning
            family counts toward trials to rescore its prior winner.
        on_trial: Called with (name, family, frozen_trial) after a completed
            or skipped Optuna trial, before early stopping or holdout.
        on_error: Raise on failures or skip a candidate on estimator errors.
        seed: Unsigned 32-bit seed for the sampler.

    Returns:
        The fixed winner, rankings and holdout results. By default, rows count
        equally across series and leads. Later fits can use earlier holdout
        outcomes after release. The winner never changes on the holdout.

    Raises:
        ValueError: If no validation labels are available before the cutoff
            or the panel, search or run settings are invalid.
        ImportError: If a requested Optuna sampler is unavailable.
    """
    horizon = _validation.positive(horizon, "horizon")
    objective = _objective.Objective(
        direction,
        metric,
        direction_penalty,
        _lead_weights.validate(horizon_weight, horizon),
    )
    failures = errors.policy(on_error)
    windows = _validation.positive(windows, "windows")
    holdout = _validation.positive(holdout, "holdout")
    step = horizon if step is None else _validation.positive(step, "step")
    trials = _validation.positive(trials, "trials")
    _tuning_trials.validate_seed(seed)
    _check_source(suggest, models, trials, seed)
    _tuning_trials.validate(suggest, sampler_factory, on_trial)
    prepared = _prepare(data, freq=freq, known=known)
    if loss is not None:
        _check_loss(loss, objective)
        objective = _tuning_loss.FoldLoss(loss, prepared, horizon, max_history)
    budget = _budget.Budget(time_limit, patience, objective.keys)
    offset = horizon + (holdout - 1) * step
    if len(prepared.dates) <= offset + windows * step:
        raise ValueError("Not enough history for validation and holdout")
    cutoff = prepared.dates[-offset]
    if isinstance(suggest, _seasonal_search.SeasonalSearch):
        origins = _output.schedule(
            prepared, horizon, windows, step, False, holdout
        )
        suggest = suggest.bind(prepared, origins, horizon, max_history)
    persistence = _tuning_study.build(
        storage,
        study_name,
        resume,
        suggest,
        prepared.frame,
        "tune",
        (int(seed), freq, tuple(known), horizon, windows, step, max_history),
        objective if loss is None else loss,
        sampler_factory,
        boundary=(cutoff, max(horizon - step, 0)),
    )

    def evaluate(candidates, count, skip):
        past, _ = runner.evaluate(
            prepared,
            candidates,
            horizon=horizon,
            windows=count,
            step=step,
            max_history=max_history,
            level=None,
            calibration_window=None,
            ensemble=False,
            select=False,
            live=False,
            direction=direction,
            skip=skip,
        )
        return past

    def validate(candidates):
        candidates = _budget.validation_models(candidates, failures)
        rows = evaluate(candidates, windows, holdout)
        eligible = rows[rows["available_at"] < cutoff]
        if eligible.empty:
            raise ValueError("No validation labels released before the holdout")
        return objective.leaderboard(eligible)

    if suggest is not None:
        ranking, models, parameters = _search(
            validate,
            suggest,
            trials,
            int(seed),
            objective,
            budget,
            failures=failures,
            sampler_factory=sampler_factory,
            on_trial=on_trial,
            persistence=persistence,
        )
    else:
        if models is None:
            origins = _output.schedule(
                prepared, horizon, windows, step, False, holdout
            )
            models = runner.usual_models(
                prepared, origins[0], horizon, max_history, objective.track
            )
        parameters = models.settings() if isinstance(models, _Grid) else {}
        models = _output.lineup(models)
        ranking = budget.evaluate(models, validate, failures=failures)
        if budget.report is not None or failures:
            names = set(ranking["model"])
            parameters = {
                key: value for key, value in parameters.items() if key in names
            }
    winner = ranking["model"].iloc[0]
    best = {winner: models[winner]}
    predictions = evaluate(best, holdout, 0)
    return TuningResult(
        winner,
        best,
        cutoff,
        ranking,
        objective.leaderboard(predictions),
        predictions,
        parameters,
        budget.report,
        errors.report(failures),
    )
