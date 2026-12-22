# SPDX-License-Identifier: SUL-1.0
"""Searches pooled tabular regressors with rolling validation."""

from collections import abc
import importlib.util
from typing import Any

import numpy as np

from falak_ml.forecast import _horizon_features
from falak_ml.forecast import _ragged
from falak_ml.forecast import _tabular_learners as learners
from falak_ml.forecast import _validation
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.predictor import Predictor
from falak_ml.forecast.regression import _Regression, regression
from falak_ml.forecast.search_presets import _constructors


def _choices(
    values: abc.Sequence[str], allowed: tuple[str, ...], key: str
) -> tuple[str, ...]:
    """Rejects duplicates and ambiguity in a budget-sensitive trial order."""
    if isinstance(values, str) or not isinstance(values, abc.Sequence):
        raise TypeError(f"{key} must be an ordered sequence of names")
    if (
        not values
        or any(not isinstance(v, str) or v not in allowed for v in values)
        or len(set(values)) != len(values)
    ):
        raise ValueError(f"Choose distinct {key} from {allowed}")
    return tuple(values)


def _families(
    families: abc.Sequence[str] | None, preset: str
) -> tuple[str, ...]:
    """Discovers optional packages only when the expanded preset is used."""
    if not isinstance(preset, str) or preset not in ("portable", "expanded"):
        raise ValueError("preset must be portable or expanded")
    if families is not None:
        return _choices(families, learners.FAMILIES, "families")
    if preset == "portable":
        return learners.PORTABLE
    return (
        learners.PORTABLE
        + learners.BOOSTED
        + tuple(
            name
            for name in learners.OPTIONAL
            if importlib.util.find_spec(name) is not None
        )
    )


def _strategies(
    strategies: abc.Sequence[str] | None,
    horizon: int,
    past: abc.Sequence[str],
    selection: _horizon_features.Selection | None,
) -> tuple[str, ...]:
    """Skips strategies that require unavailable recursive features."""
    has_past = bool(_ragged.names(past))
    if selection is not None and not isinstance(selection, abc.Mapping):
        raise TypeError("known_by_horizon must map leads to column names")
    allowed = ("stacked", "direct")
    if not selection and not (has_past and horizon > 1):
        allowed += ("recursive",)
    if strategies is None:
        return ("direct",) if horizon == 1 else allowed
    return _choices(strategies, allowed, "strategies")


def tabular_models(
    horizon: int,
    *,
    preset: str = "portable",
    families: abc.Sequence[str] | None = None,
    strategies: abc.Sequence[str] | None = None,
    rounds: int = 1,
    seed: int = 0,
    past: abc.Sequence[str] = (),
    known_by_horizon: _horizon_features.Selection | None = None,
    **regression_options: Any,
) -> dict[str, _Regression]:
    """Builds ordered candidates for Predictor.fit or backtesting.

    Every round tries the same settings across strategies, visiting each
    family before moving to the next strategy. The first round uses defaults.
    Later rounds draw new settings from a seeded distribution. Ordinary least
    squares stops after its two distinct intercept choices.

    Args:
        horizon: Number of periods to forecast.
        preset: "portable" for six archive-compatible learners or "expanded"
            to also try gradient boosting and installed optional boosters.
        families: Explicit names in search order, overriding preset choices.
        strategies: Ordered subset of stacked, direct and recursive. Defaults
            to direct for one step, otherwise all compatible strategies.
        rounds: Number of configurations per family and strategy.
        seed: Unsigned 32-bit seed for all draws and stochastic estimators.
        past: Names of observed inputs, used to check strategy compatibility.
            Also pass these to the predictor.
        known_by_horizon: Per-lead known columns, as on the predictor.
        **regression_options: Fixed features such as lags, windows, ewm,
            calendar, transforms or scale, forwarded to regression().

    Returns:
        Named recipes, with extra rounds numbered from two.
    """
    horizon = _validation.positive(horizon, "horizon")
    rounds = _validation.positive(rounds, "rounds")
    if (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, (bool, np.timedelta64))
        or not 0 <= int(seed) < 2**32
    ):
        raise ValueError("seed must be an unsigned 32-bit integer")
    if {"strategy", "estimator"}.intersection(regression_options):
        raise ValueError("Use strategies and families to configure learners")
    names = _families(families, preset)
    methods = _strategies(strategies, horizon, past, known_by_horizon)
    regression(**regression_options)
    optional = _constructors(names)
    models = {}
    for trial in range(rounds):
        suffix = f"_{trial + 1}" if trial else ""
        for method in methods:
            for name in names:
                if name == "linear" and trial >= 2:
                    continue
                model = learners.estimator(name, trial, int(seed), optional)
                models[f"{name}_{method}{suffix}"] = regression(
                    model, strategy=method, **regression_options
                )
    return models


def auto_tabular(
    data: DataSource,
    *,
    horizon: int,
    preset: str = "portable",
    families: abc.Sequence[str] | None = None,
    strategies: abc.Sequence[str] | None = None,
    rounds: int = 1,
    seed: int = 0,
    regression_options: abc.Mapping[str, Any] | None = None,
    past: abc.Sequence[str] = (),
    known_by_horizon: _horizon_features.Selection | None = None,
    windows: int = 3,
    step: int | None = None,
    calibration_windows: int = 0,
    ensemble_size: int = 10,
    time_limit: float | None = None,
    patience: int | None = None,
    **predictor_options: Any,
) -> Predictor:
    """Selects and refits pooled regressors using rolling validation.

    Args:
        data: Training panel with all declared features and release times.
        horizon: Number of steps to forecast.
        preset: Candidate preset for tabular_models().
        families: Optional ordered list overriding the preset.
        strategies: Optional ordered list of forecasting strategies.
        rounds: Number of candidate configurations per family and strategy.
        seed: Unsigned 32-bit seed.
        regression_options: Feature options for every regression, including
            rolling windows. The separate windows argument counts origins.
        past: Observed inputs available at the target's release.
        known_by_horizon: Subsets of future features available at each lead.
        windows: Number of validation origins.
        step: Periods between validation origins.
        calibration_windows: Later disjoint blocks for interval calibration.
        ensemble_size: Maximum greedy selection steps, one for a single model.
        time_limit: Soft limit on validation time in seconds.
        patience: Stop after this many trials without improvement.
        **predictor_options: Remaining Predictor parameters, including freq,
            known, static, categorical, sample_weight, metric, direction and
            horizon_weight.

    Returns:
        A fitted Predictor retaining each completed candidate and its
        validation predictions. Saving requires archive-compatible models.
    """
    predictor = Predictor(
        horizon,
        past=past,
        known_by_horizon=known_by_horizon,
        **predictor_options,
    )
    if regression_options is not None and not isinstance(
        regression_options, abc.Mapping
    ):
        raise TypeError("regression_options must be a mapping")
    candidates = tabular_models(
        horizon,
        preset=preset,
        families=families,
        strategies=strategies,
        rounds=rounds,
        seed=seed,
        past=past,
        known_by_horizon=known_by_horizon,
        **({} if regression_options is None else regression_options),
    )
    return predictor.fit(
        data,
        candidates,
        windows=windows,
        step=step,
        calibration_windows=calibration_windows,
        ensemble_size=ensemble_size,
        time_limit=time_limit,
        patience=patience,
    )
