# SPDX-License-Identifier: SUL-1.0
"""Select recipes within each family and blend on later released windows."""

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
from falak_ml.forecast import _output
from falak_ml.forecast import _portfolio_fit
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
from falak_ml.forecast import _validation
from falak_ml.forecast import tuning
from falak_ml.forecast._auto_search import auto_search, FamilySearch
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.predictor import Predictor


@dataclasses.dataclass(frozen=True, eq=False)
class PortfolioResult:
    """A fitted blend and the earlier trial evidence used to select members.

    Attributes:
        predictor: New Predictor fitted with the winning family recipes.
        winners: Deployed member names mapped to the winning trial names.
        validation: Ranked trial scores including family names.
        parameters: Sampled settings by trial name.
        failures: One row per skipped search trial.
        search: Progress for time or patience limited searches.
        variants_per_family: Maximum number of trials promoted per family.
        family_order: Family names with successful trials in requested order.
    """

    predictor: Predictor
    winners: dict[str, str]
    validation: pd.DataFrame
    parameters: dict[str, dict[str, Any]]
    failures: pd.DataFrame
    search: _budget.SearchReport | None
    variants_per_family: int = 1
    family_order: tuple[str, ...] = ()

    @objects.writes
    def save(
        self, path: str | os.PathLike[str], *, data_only: bool = False
    ) -> None:
        """Saves the fitted predictor, sampled parameters and trial reports."""
        with objects.fallback(self, path, data_only):
            _portfolio_io.save(path, self)

    @classmethod
    @objects.reads
    def load(
        cls,
        path: str | os.PathLike[str],
        *,
        checkpoints: abc.Collection[Checkpoint] = (),
        trusted: bool = False,
        sha256: str | None = None,
    ) -> "PortfolioResult":
        """Restores a saved portfolio with optional trusted checkpoints."""
        if objects.stored(path):
            return objects.restored(path, cls, trusted)
        return cls(**_portfolio_io.load(path, checkpoints))

    @property
    def best_params(self) -> dict[str, dict[str, Any]]:
        """Returns an independent copy of the winning settings per member."""
        return {
            family: copy.deepcopy(self.parameters[name])
            for family, name in self.winners.items()
        }


def _proposals(config, families):
    """Preserves the requested family order, including tied winners."""
    if families is None:
        strategies = ("direct", "stacked")
        if not config.past and not config.known_by_horizon:
            strategies = ("recursive", *strategies)
        families = auto_search(
            ("ridge", "extra_trees"), strategies=strategies, differences=False
        )
    if isinstance(families, FamilySearch):
        if families.differences:
            raise ValueError(
                "Predictor requires auto_search(differences=False)"
            )
        return families.names, families
    if not isinstance(families, abc.Mapping):
        raise TypeError("families must be an auto_search or named callbacks")
    callbacks = _output.lineup(families, wrap=False)
    return tuple(callbacks), callbacks


def tune_portfolio(
    data: DataSource,
    predictor: Predictor,
    *,
    families: FamilySearch | abc.Mapping[str, _types.Suggest] | None = None,
    preset: str | None = None,
    exclude: abc.Sequence[str] = (),
    trials: int = 10,
    variants_per_family: int = 1,
    seed: int = 0,
    windows: splits.Windows = None,
    ensemble_windows: int = 3,
    calibration_windows: int = 0,
    validation_refit: presets.Refit = "preset",
    ensemble_size: int = 10,
    patience: int | None = None,
    time_limit: float | None = None,
    on_error: str = "raise",
) -> PortfolioResult:
    """Tunes separate model families before fitting a validation blend.

    Args:
        data: Training history with any predictor input and release columns.
        predictor: Template specifying horizon, feature roles and loss.
        families: An auto_search with differences disabled or a mapping
            from names to Optuna trial callbacks returning managed recipes.
            Defaults to Ridge and Extra Trees using NumPy sampling.
        preset: Use a Predictor preset in place of families. Evaluate each
            eligible recipe once, then tune pooled regressors round-robin.
            A pretrained preset keeps its published model unless the blend
            beats it with 90% confidence.
        exclude: Names to omit from the preset before allocating trials.
        trials: Total trial budget. Allow at least one per eligible family.
            Presets without pooled regressors finish after one pass.
        variants_per_family: Promote up to this many ranked trials per family.
            The first keeps the family name. Later names use numeric suffixes.
        seed: Unsigned 32-bit search seed.
        windows: Early blocks for family selection. Set to "auto" for up
            to five released blocks before blending and calibration.
            Defaults to three, or "auto" with best_quality or best.
        ensemble_windows: Later blocks to estimate blend weights.
        calibration_windows: Additional final blocks for interval calibration.
        validation_refit: Refit once, every origin or every N origins.
            "auto" uses the rounded square root of each stage's window
            count. "preset" uses "auto" for best_quality and best, else True.
        ensemble_size: Number of greedy member choices with replacement.
        patience: Stop after this many trials without a global improvement.
        time_limit: Shared soft deadline in seconds. The search reserves a
            share for later validation, calibration and full refits. At least
            one successful member is attempted even if time has run out.
        on_error: Set to "skip" to discard estimator failures during search
            and fitting. The fitted predictor reports later failures.

    Returns:
        Search evidence and a new Predictor. Only families with completed
        trials contribute to the blend. All supplied data enter final fits.
    """
    if not isinstance(predictor, Predictor):
        raise TypeError("Expected a Predictor template")
    _short_series.reject(predictor, "tune_portfolio", ("missing_inputs",))
    if (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, (bool, np.timedelta64))
        or not 0 <= int(seed) < 2**32
    ):
        raise ValueError("seed must be an unsigned 32-bit integer")
    trials = _validation.positive(trials, "trials")
    variants_per_family = _validation.positive(
        variants_per_family, "variants_per_family"
    )
    windows = splits.default_windows(windows, preset)
    automatic = isinstance(windows, str) and windows == "auto"
    if not automatic:
        windows = _origins.windows(windows, None, None)
    ensemble_windows = _validation.positive(
        ensemble_windows, "ensemble_windows"
    )
    ensemble_size = _validation.positive(ensemble_size, "ensemble_size")
    _portfolio_presets.validate(preset, exclude, families, "families")
    blend_refit = presets.cadence(
        validation_refit, preset, ensemble_windows, None
    )
    _refit_schedule.interval(blend_refit, "validation_refit")
    plan.validate_windows(calibration_windows)
    # pylint: disable=protected-access
    config = predictor._config
    failures = errors.policy(on_error)
    budget = _budget.Budget(time_limit, patience, config.objective.keys)
    history = config.normalize(data)
    config = config.scaled(history)
    objective = config.objective
    blend = plan.selection_history(
        history, config.horizon * int(calibration_windows)
    )
    try:
        prefix = plan.selection_history(
            blend, config.horizon * ensemble_windows
        )
    except ValueError as error:
        raise ValueError(
            "Not enough released history before ensemble_windows"
        ) from error

    if preset is None:
        names, suggest = _proposals(config, families)
        requirements = _predictor_search.requirements(config, suggest)
    else:
        requirements = minimum.Requirements(None, preset, exclude, on_error)
    if automatic:
        windows = splits.automatic_count(
            config, prefix, config.horizon, requirements
        )
    search_refit = presets.cadence(validation_refit, preset, windows, None)
    if preset is None:
        if requirements is not None:
            suggest = requirements.bind(
                config,
                prefix,
                windows,
                None,
                None,
                later=(
                    (blend, ensemble_windows),
                    (history, calibration_windows),
                ),
            )
        extra = len(names)
    else:
        suggest = _portfolio_presets.search(
            config,
            prefix,
            windows,
            None,
            None,
            preset,
            exclude,
            int(seed),
            later=((blend, ensemble_windows), (history, calibration_windows)),
        )
        names = suggest.names
        extra = len(suggest.tunable)
        trials = suggest.trial_count(trials)
    slots = min(trials, len(names) + extra * (variants_per_family - 1))
    budget.reserve(
        trials * windows,
        slots * (ensemble_windows + int(calibration_windows) + 1),
    )

    def validate(models):
        lineup = plan.lineup(config, copy.deepcopy(models))
        rows = fitting._backtests(
            config,
            prefix,
            windows,
            None,
            lineup,
            cutoffs=None,
            timings={},
            refit=search_refit,
        )
        return objective.leaderboard(rows)

    ranking, models, parameters = tuning._search(
        validate,
        suggest,
        trials,
        int(seed),
        objective,
        budget,
        failures=failures,
        portfolio=True,
    )
    available = set(ranking.family)
    order = tuple(name for name in names if name in available)
    promoted = _portfolio_fit.promotions(ranking, order, variants_per_family)
    state = _portfolio_fit.deploy(
        config,
        history,
        blend,
        models,
        promoted,
        ensemble_windows,
        calibration_windows,
        blend_refit,
        ensemble_size,
        preset,
        on_error,
        time_limit,
        budget,
    )
    if calibration_windows:
        calibration.check(state, config.horizon)
    trained = copy.copy(predictor)
    trained._config, trained._fit = config, state
    winners = {name: promoted[name] for name in state.members}
    return PortfolioResult(
        trained,
        winners,
        ranking,
        parameters,
        errors.report(failures),
        budget.report,
        variants_per_family,
        order,
    )
