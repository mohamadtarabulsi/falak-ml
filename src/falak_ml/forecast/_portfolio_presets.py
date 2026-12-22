# SPDX-License-Identifier: SUL-1.0
"""Seed each Predictor family once before tuning pooled regression recipes."""

from collections import abc
import dataclasses

import numpy as np

from falak_ml.forecast import _predictor_plan as plan
from falak_ml.forecast import _predictor_presets as presets
from falak_ml.forecast._auto_search import FamilySearch, Trial
from falak_ml.forecast.regression import _Regression
from falak_ml.forecast.search_presets import search_preset


@dataclasses.dataclass(frozen=True)
class _PresetSearch(FamilySearch):
    """Schedules fixed local and neural models only in the first pass."""

    tunable: tuple[int, ...]

    def trial_count(self, trials):
        """Avoids rerunning fixed recipes when no variants can be sampled."""
        return trials if self.tunable else min(trials, len(self.names))

    def draw(self, index: int, rng: np.random.Generator) -> tuple[int, Trial]:
        """Prioritizes coverage before allocating extra trials round-robin."""
        offset = index - len(self.names)
        slot = index if offset < 0 else self.tunable[offset % len(self.tunable)]
        return slot, Trial(
            rng,
            {
                "family": self.names[slot],
                "variant": "default" if offset < 0 else "tuned",
            },
        )

    def __call__(self, trial):
        """Keeps the deployment strategy and limits of each preset member."""
        return self.suggest(trial)


def _variant(name, model, trial, seed):
    """Stays within the original recipe's released history requirement."""
    width = model.spec.width
    recent = tuple(range(1, min(3, width) + 1))
    profiles = ((1,), recent, model.spec.lags)
    labels = {",".join(map(str, lags)): lags for lags in profiles}
    lags = trial.suggest_categorical("lags", tuple(labels))
    sizes = tuple(sorted({0, min(3, width), width} - {1}))
    window = trial.suggest_categorical("window", sizes)
    alpha = trial.suggest_categorical("ewm", (0.0, 0.1, 0.5))
    family = (
        "gradient_boosting"
        if name == "boosting"
        else name.removeprefix("direct_")
    )
    propose = search_preset(
        family,
        seed=seed,
        strategy=trial.suggest_categorical("strategy", (model.strategy,)),
        scale=trial.suggest_categorical("scale", (True, False)),
        lags=labels[lags],
        windows=(window,) if window else (),
        ewm=(alpha,) if alpha else (),
    )
    return propose(trial)


def validate(preset, exclude, alternative, key):
    """Rejects ambiguous choices before reading the panel."""
    if preset is not None and alternative is not None:
        raise ValueError(f"Choose either {key} or preset")
    if preset is None and (
        isinstance(exclude, (str, bytes))
        or not isinstance(exclude, abc.Sequence)
        or exclude
    ):
        raise ValueError("exclude requires a preset")


def search(
    config, prefix, windows, step, cutoffs, preset, exclude, seed, *, later
):
    """Builds a reproducible search over the eligible Predictor lineup."""
    recipes = presets.recipes(
        config, prefix, windows, step, cutoffs, preset, later=later
    )
    # pylint: disable-next=protected-access
    choices = plan._filter(recipes, exclude, preset)
    names = tuple(choices)
    tunable = tuple(
        i
        for i, name in enumerate(names)
        if isinstance(choices[name], _Regression)
    )

    def propose(trial):
        family = trial.suggest_categorical("family", names)
        recipe = choices[family]
        options = ("default",)
        if isinstance(recipe, _Regression):
            options = ("default", "tuned")
        if trial.suggest_categorical("variant", options) == "default":
            return recipe
        return _variant(family, recipe, trial, seed)

    return _PresetSearch(names, propose, 1, (), False, "random", tunable)
