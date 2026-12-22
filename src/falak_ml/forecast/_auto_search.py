# SPDX-License-Identifier: SUL-1.0
"""Joint feature and estimator search with one study per model family."""

from collections import abc
import dataclasses
from typing import Any

import numpy as np

from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _validation
from falak_ml.forecast.regression import regression
from falak_ml.forecast.search_presets import search_preset
from falak_ml.forecast.transforms import transform


class Trial:
    """Samples the preset parameter space or checks a complete saved point."""

    def __init__(
        self,
        rng: np.random.Generator | None,
        fixed: abc.Mapping[str, Any],
    ) -> None:
        self.params: dict[str, Any] = {}
        self._rng = rng
        self._fixed = fixed

    @property
    def replaying(self) -> bool:
        """Whether all suggestions must come from saved parameters."""
        return self._rng is None

    def _draw(self, name: str, draw: abc.Callable, valid: abc.Callable) -> Any:
        if name in self._fixed:
            value = self._fixed[name]
        elif self._rng is not None:
            value = draw(self._rng)
        else:
            raise ValueError(f"Missing parameter {name}.")
        if not valid(value):
            raise ValueError(f"Invalid parameter {name}.")
        self.params[name] = value
        return value

    def suggest_categorical(self, name: str, choices: abc.Sequence[Any]) -> Any:
        """Chooses uniformly, distinguishing booleans from numbers."""
        return self._draw(
            name,
            lambda rng: choices[int(rng.integers(len(choices)))],
            lambda value: any(
                isinstance(value, type(item))
                and isinstance(value, bool) == isinstance(item, bool)
                and value == item
                for item in choices
            ),
        )

    def suggest_int(
        self, name: str, low: int, high: int, *, step: int = 1
    ) -> int:
        """Chooses an integer in the inclusive stepped range."""
        # Older in-memory searches allowed deeper boosters. Replay those
        # draws without relaxing the depth limit on new, portable recipes.
        if self._rng is None and name in (
            "hist_boosting.max_depth",
            "gradient_boosting.max_depth",
        ):
            high = 16
        choices = range(low, high + 1, step)
        return self._draw(
            name,
            lambda rng: choices[int(rng.integers(len(choices)))],
            lambda value: isinstance(value, int)
            and not isinstance(value, bool)
            and value in choices,
        )

    def suggest_float(
        self, name: str, low: float, high: float, *, log: bool = False
    ) -> float:
        """Chooses a real number on the linear or log scale."""

        def sample(rng: np.random.Generator) -> float:
            if log:
                return float(np.exp(rng.uniform(np.log(low), np.log(high))))
            return float(rng.uniform(low, high))

        return self._draw(
            name,
            sample,
            lambda value: isinstance(value, (float, int))
            and not isinstance(value, bool)
            and low <= value <= high,
        )


@dataclasses.dataclass(frozen=True)
class FamilySearch:
    """Builds a forecaster from a sampled or replayed parameter set."""

    names: tuple[str, ...]
    suggest: abc.Callable
    season: int
    strategies: tuple[str, ...]
    differences: bool
    sampler: str

    def draw(self, index: int, rng: np.random.Generator) -> tuple[int, Trial]:
        """Selects the next family and starts a reproducible random trial."""
        slot = index % len(self.names)
        return slot, Trial(rng, {"model": self.names[slot]})

    def replay(self, params: abc.Mapping[str, Any]) -> Forecaster:
        """Rebuilds one trial from the preset and its saved settings."""
        if not isinstance(params, abc.Mapping):
            raise TypeError("Expected a mapping of parameters.")
        trial = Trial(None, params)
        model = self(trial)
        if trial.params.keys() != params.keys():
            raise ValueError("Unexpected parameters for the selected family.")
        return model

    def _spaces(self):
        return {
            "recent": (1, 2, 3),
            "seasonal": (1, self.season),
            "multi_season": (1, 2, self.season, 2 * self.season),
        }, (0, self.season, 2 * self.season)

    def __call__(self, trial: Any) -> Forecaster:
        """Chooses a feature recipe around the sampled regression family."""
        sampled = self.suggest(trial)
        lags, windows = self._spaces()
        # The original, unbound search must replay the short-history recipe.
        if not lags or isinstance(trial, Trial) and trial.replaying:
            lags["last"] = (1,)
        profile = trial.suggest_categorical("lags", tuple(lags))
        window = trial.suggest_categorical("window", windows)
        alpha = trial.suggest_categorical("ewm", (0.0, 0.1, 0.5))
        model = regression(
            sampled.estimator,
            calendar=sampled.calendar,
            strategy=trial.suggest_categorical("strategy", self.strategies),
            lags=tuple(dict.fromkeys(lags[profile])),
            windows=(window,) if window else (),
            ewm=(alpha,) if alpha else (),
        )
        if self.differences:
            choices = (0, 1) if self.season == 1 else (0, 1, self.season)
            lag = trial.suggest_categorical("differences", choices)
            if lag:
                return transform(model, differences=lag)
        return model


@dataclasses.dataclass(frozen=True)
class BoundedSearch(FamilySearch):
    """Keeps one parameter space across all folds and study trials."""

    width: int

    def _spaces(self):
        lags, windows = super()._spaces()
        return (
            {k: v for k, v in lags.items() if max(v) <= self.width},
            tuple(w for w in windows if w <= self.width),
        )


def auto_search(
    name: str | abc.Sequence[str] = ("ridge", "extra_trees", "hist_boosting"),
    *,
    season_length: int = 7,
    strategies: abc.Sequence[str] = ("recursive", "direct", "stacked"),
    differences: bool = True,
    sampler: str = "random",
    seed: int = 42,
) -> FamilySearch:
    """Creates a balanced search over tabular estimators and input features.

    Args:
        name: One family or distinct families from search_preset_names().
        season_length: Positive number of periods in a season.
        strategies: Ordered subset of regression forecast strategies.
        differences: Allow trials to include first or seasonal differencing.
        sampler: "tpe" for independent Optuna studies per family or "random"
            for uniform or log-uniform draws with NumPy.
        seed: Seed for stochastic estimators. Set tune(seed=) separately.

    Returns:
        A tune(suggest=...) callback. The total trial budget is split across
        families in the supplied order. Use at least one trial per family.
        Optional time and patience limits may end the search earlier.

    Raises:
        ValueError: For invalid season, strategies, differences or seed.
        TypeError: If the names are unordered.
        ImportError: If a requested estimator is unavailable.
    """
    season = _validation.positive(season_length, "season_length")
    if (
        not isinstance(strategies, abc.Sequence)
        or isinstance(strategies, str)
        or not strategies
        or any(
            not isinstance(item, str)
            or item not in ("recursive", "direct", "stacked")
            for item in strategies
        )
        or len(set(strategies)) != len(strategies)
    ):
        raise ValueError("Choose distinct regression strategies in order.")
    if not isinstance(differences, bool):
        raise ValueError("differences must be boolean.")
    if not isinstance(sampler, str) or sampler not in ("tpe", "random"):
        raise ValueError("Choose sampler='tpe' or 'random'.")
    suggest = search_preset(name, seed=seed)
    names = (name,) if isinstance(name, str) else tuple(name)
    return FamilySearch(
        names, suggest, season, tuple(strategies), differences, sampler
    )
