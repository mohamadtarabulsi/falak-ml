# SPDX-License-Identifier: SUL-1.0
"""Search tabular estimators and forecast strategies on Polars panels."""

from __future__ import annotations

from collections import abc
from typing import Any

from falak_ml.forecast import polars_input, polars_options, tabular
from falak_ml.forecast.polars_tuning import (
    PolarsTuningResult,
    tune_polars,
)


def auto_polars(
    data: polars_input.Source,
    *,
    horizon: int | abc.Sequence[int],
    windows: int,
    preset: str = "portable",
    families: abc.Sequence[str] | None = None,
    strategies: abc.Sequence[str] | None = None,
    rounds: int = 1,
    seed: int = 0,
    configurations: abc.Mapping[str, abc.Mapping[str, Any]] | None = None,
    **options: Any,
) -> PolarsTuningResult:
    """Select and refit a native Polars regression on rolling forecasts.

    Args:
        data: Polars DataFrame, LazyFrame, CSV or Parquet history.
        horizon: Number of steps or increasing list of leads to compare.
        windows: Number of origins for model selection before any holdout.
        preset: "portable" for six serializable regressors or "expanded"
            to include gradient boosting and installed optional boosters.
        families: Explicit learner names, overriding the preset.
        strategies: Ordered subset of stacked, direct and recursive.
            Defaults to direct for one step, otherwise all strategies
            compatible with past and known_by_horizon inputs.
        rounds: Configurations per family and strategy. The first round
            uses defaults. Ordinary least squares stops after two rounds.
        seed: Unsigned 32-bit seed for draws and stochastic estimators.
        configurations: Additional feature or transform settings by
            candidate name, for example {"ridge_direct": {"lags": (1,)}}.
        **options: Remaining tune_polars arguments, including holdout,
            horizon_weight, direction, time_limit, categorical and shared
            fit options.

    Returns:
        Leaderboard, rolling predictions, optional holdout scores and
        the winning PolarsFitted model trained on the available history.
    """
    if "models" in options or "strategy" in options:
        raise ValueError("Use families and strategies to choose candidates")
    recipes = tabular.tabular_models(
        polars_options.normalize_leads(horizon)[-1],
        preset=preset,
        families=families,
        strategies=strategies,
        rounds=rounds,
        seed=seed,
        past=options.get("past", ()),
        known_by_horizon=options.get("known_by_horizon"),
    )
    if configurations is None:
        configurations = {}
    if not isinstance(configurations, abc.Mapping) or (
        set(configurations) - set(recipes)
    ):
        raise ValueError("configurations must map candidate names to options")
    plans = {}
    for name, recipe in recipes.items():
        extra = configurations.get(name, {})
        if not isinstance(extra, abc.Mapping) or "strategy" in extra:
            raise ValueError(
                f"Expected feature or transform options for {name}"
            )
        plans[name] = {"strategy": recipe.strategy, **extra}
    return tune_polars(
        data,
        {name: recipe.estimator for name, recipe in recipes.items()},
        horizon=horizon,
        windows=windows,
        configurations=plans,
        **options,
    )
