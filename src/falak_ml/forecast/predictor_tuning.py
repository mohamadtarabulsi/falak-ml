# SPDX-License-Identifier: SUL-1.0
"""Select and deploy one managed Predictor recipe on released windows."""

from collections import abc
import copy
import dataclasses
import os
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _budget
from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _origins
from falak_ml.forecast import _portfolio_io
from falak_ml.forecast import _portfolio_presets
from falak_ml.forecast import _predictor_calibration as calibration
from falak_ml.forecast import _predictor_fit as fitting
from falak_ml.forecast import _predictor_minimum as minimum
from falak_ml.forecast import _types
from falak_ml.forecast.checkpoints import Checkpoint
from falak_ml.forecast import objects
from falak_ml.forecast import _predictor_plan as plan
from falak_ml.forecast import _predictor_presets as presets
from falak_ml.forecast import _predictor_search
from falak_ml.forecast import _predictor_validation as splits
from falak_ml.forecast import _refit_schedule
from falak_ml.forecast import _short_series
from falak_ml.forecast import _tuning_study
from falak_ml.forecast import _tuning_trials
from falak_ml.forecast import _validation
from falak_ml.forecast import tuning
from falak_ml.forecast._auto_search import auto_search, FamilySearch
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.predictor import Predictor


@dataclasses.dataclass(frozen=True, eq=False)
class PredictorTuningResult:
    """Selection evidence and the winning fitted Predictor.

    Attributes:
        predictor: A new predictor fitted on all supplied training history.
        best_model: Winning trial name, also a deployed model name.
        validation: One leaderboard row per completed trial.
        parameters: Sampled settings keyed by trial name.
        failures: One row per skipped candidate with stage and message.
        search: Progress when a time or patience budget was specified.
    """

    predictor: Predictor
    best_model: str
    validation: pd.DataFrame
    parameters: dict[str, dict[str, Any]]
    search: _budget.SearchReport | None

    @objects.writes
    def save(
        self, path: str | os.PathLike[str], *, data_only: bool = False
    ) -> None:
        """Saves the winning predictor, trial evidence and sampled settings."""
        with objects.fallback(self, path, data_only):
            _portfolio_io.save(path, self, tuned=True)

    @classmethod
    @objects.reads
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        checkpoints: abc.Collection[Checkpoint] = (),
        trusted: bool = False,
        sha256: str | None = None,
    ) -> "PredictorTuningResult":
        """Restores the fitted winner and the complete trial leaderboard."""
        if objects.stored(path):
            return objects.restored(path, cls, trusted)
        return cls(**_portfolio_io.load(path, checkpoints, tuned=True))

    @property
    def failures(self) -> pd.DataFrame:
        """Returns an independent copy of skipped candidate diagnostics."""
        return self.predictor.failed_models()

    @property
    def best_params(self) -> dict[str, Any]:
        """Returns the winning trial's settings for replay."""
        return copy.deepcopy(self.parameters[self.best_model])


def _proposal(config, suggest):
    """Selects defaults compatible with the template's input roles."""
    if suggest is None:
        strategies = ("direct", "stacked")
        if not config.past and not config.known_by_horizon:
            strategies = ("recursive", *strategies)
        return auto_search("ridge", strategies=strategies, differences=False)
    if isinstance(suggest, FamilySearch) and suggest.differences:
        raise ValueError(
            "Predictor requires auto_search(differences=False). To try "
            "differences, pass a function as suggest that returns "
            "forecast.transform(recipe, differences=1)."
        )
    if not callable(suggest):
        raise TypeError("suggest must be callable")
    return suggest


def tune_predictor(
    data: DataSource,
    predictor: Predictor,
    *,
    suggest: _types.Suggest | None = None,
    preset: str | None = None,
    exclude: abc.Sequence[str] = (),
    trials: int = 10,
    seed: int = 0,
    tuning_data: DataSource | None = None,
    windows: splits.Windows = None,
    step: int | None = None,
    cutoffs: _origins.Cutoffs | None = None,
    validation_refit: presets.Refit = "preset",
    calibration_windows: int = 0,
    patience: int | None = None,
    time_limit: float | None = None,
    on_error: str = "raise",
    sampler_factory: _types.SamplerFactory | None = None,
    on_trial: _types.OnTrial | None = None,
    storage: Any = None,
    study_name: str | None = None,
    resume: bool = False,
) -> PredictorTuningResult:
    """Tunes recipes using the template's feature roles and loss.

    Args:
        data: Training panel including optional release timestamps.
        predictor: Configuration template. Its fitted state is never used.
        suggest: An auto_search with differences disabled, or an Optuna
            callback returning one Predictor-compatible recipe per trial.
            Defaults to Ridge with sampled lag, calendar and strategy choices.
        preset: Predictor quality preset in place of suggest. Tests each
            eligible recipe once, then tunes pooled regressions in turn.
        exclude: Recipe names to omit from a preset before allocating trials.
        trials: Maximum total trials. Allow one per remaining family.
        on_error: Raise on failures or skip a candidate on estimator errors.
        seed: Unsigned 32-bit sampler seed.
        sampler_factory: Return a fresh Optuna sampler given a family name
            (None for a plain suggest) and the corresponding integer seed.
        storage: Optuna storage URL or object. Requires study_name.
        study_name: Run identifier, suffixed with ::family for auto_search.
        resume: Reuse compatible studies. One evaluation per returning
            family counts toward trials to rescore its prior winner.
        on_trial: Called with (name, family, frozen_trial) after each completed
            or skipped Optuna trial, before early stopping or calibration.
        tuning_data: Adjacent labeled suffix for rolling validation and refit.
            Replaces windows and cutoffs.
        windows: Number of rolling origins, or "auto" for up to five.
            Defaults to "auto" with best_quality or best, else three.
        step: Distance between successive validation origins.
        cutoffs: Explicit forecast dates instead of windows and step.
        validation_refit: Refit schedule for pooled validation models. The
            preset default is "auto" for best_quality and best, else True.
        calibration_windows: Reserve this many final nonoverlapping horizon
            blocks for the winner's calibration, outside model selection.
        patience: Stop after this many consecutive non-improving trials.
        time_limit: Seconds for the search, the calibration and the final fit.
            The first trial always finishes. A later one that runs out of time
            is dropped and listed in failures.

    Returns:
        Completed trial scores and a new Predictor fitted for deployment.
        By default a trial failure raises and leaves the template unchanged.
    """
    if not isinstance(predictor, Predictor):
        raise TypeError("Expected a Predictor template")
    _short_series.reject(predictor, "tune_predictor", ("missing_inputs",))
    if (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, (bool, np.timedelta64))
        or not 0 <= int(seed) < 2**32
    ):
        raise ValueError("seed must be an unsigned 32-bit integer")
    trials = _validation.positive(trials, "trials")
    _portfolio_presets.validate(preset, exclude, suggest, "suggest")
    plan.validate_windows(calibration_windows)
    # pylint: disable=protected-access
    config = predictor._config
    if preset is None:
        suggest = _proposal(config, suggest)
        requirements = _predictor_search.requirements(config, suggest)
    else:
        requirements = minimum.Requirements(None, preset, exclude, on_error)
    _tuning_trials.validate(suggest, sampler_factory, on_trial)
    failures = errors.policy(on_error)
    budget = _budget.Budget(
        time_limit, patience, config.objective.keys, single=True
    )
    if isinstance(windows, tuple):
        raise ValueError("Staged windows require Predictor.fit")
    history, windows, step, cutoffs, _ = splits.schedule(
        config,
        data,
        tuning_data,
        windows,
        step,
        cutoffs,
        calibration_windows,
        requirements,
    )
    config = config.scaled(history)
    objective = config.objective
    validation_refit = presets.cadence(
        validation_refit, preset, windows, cutoffs
    )
    _refit_schedule.interval(validation_refit, "validation_refit")
    width = config.horizon * int(calibration_windows)
    prefix = plan.selection(config, history, windows, step, cutoffs, width)
    if preset is not None:
        suggest = _portfolio_presets.search(
            config,
            prefix,
            windows,
            step,
            cutoffs,
            preset,
            exclude,
            int(seed),
            later=((history, calibration_windows),),
        )
        trials = suggest.trial_count(trials)
    elif requirements is not None:
        suggest = requirements.bind(
            config,
            prefix,
            windows,
            step,
            cutoffs,
            later=((history, calibration_windows),),
        )
    persistence = _tuning_study.build(
        storage,
        study_name,
        resume,
        suggest,
        prefix,
        "predictor",
        int(seed),
        config,
        windows,
        step,
        cutoffs,
        validation_refit,
        sampler_factory,
    )
    timings = {}
    best_score = best_rows = selected = None

    def validate(models):
        nonlocal best_score, best_rows, selected
        lineup = plan.lineup(config, copy.deepcopy(models))
        rows = fitting._backtests(
            config,
            prefix,
            windows,
            step,
            lineup,
            cutoffs=cutoffs,
            timings=timings,
            refit=validation_refit,
            budget=budget,
            later=calibration_windows,
        )
        board = objective.leaderboard(rows)
        score = tuple(board[key].item() for key in objective.keys)
        if best_score is None or score < best_score:
            best_rows = rows
            best_score = score
            selected = lineup
        return board

    ranking, _, parameters = tuning._search(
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
    winner = ranking.at[0, "model"]
    counts = {winner: 1}
    validation = pd.concat(
        [best_rows, fitting.combine({winner: best_rows}, counts)],
        ignore_index=True,
    )
    state = fitting._deploy(
        config,
        history,
        selected,
        validation,
        counts,
        budget.report,
        calibration_windows,
        {winner: timings[winner]},
        budget.failures(failures),
    )
    if calibration_windows:
        calibration.check(state, config.horizon)
    trained = copy.copy(predictor)
    trained._config, trained._fit = config, state
    return PredictorTuningResult(
        trained, winner, ranking, parameters, budget.report
    )
