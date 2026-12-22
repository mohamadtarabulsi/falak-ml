# SPDX-License-Identifier: SUL-1.0
"""Forecasts ranges for series that are too short to test a model on them.

A test on a past date needs more rows than one forecast has steps. Without
them, a pretrained model or a simple baseline forecasts the series unranked.
"""

import dataclasses
from typing import Final

import pandas as pd

from falak_ml.forecast import _predictor_selection as selection
from falak_ml.forecast import _preferred
from falak_ml.forecast import _quantile_candidates as candidates
from falak_ml.forecast import _quantile_schedule as plans
from falak_ml.forecast import _quantile_series
from falak_ml.forecast.baseline_quantiles import baseline_quantiles

BASELINE = "last_value"
# Stands for the number of past dates in a search that has none.
SKIP: Final = object()


@dataclasses.dataclass(frozen=True, eq=False)
class Untested:
    """One model's forecasts, with the others available on request.

    Attributes:
        model: Name of the model that was chosen without a test.
        future: Its forecast.
    """

    model: str
    future: pd.DataFrame
    _models: dict = dataclasses.field(repr=False)
    _settings: tuple = dataclasses.field(repr=False)

    @property
    def leaderboard(self) -> pd.DataFrame:
        """Returns the chosen model with an unknown error."""
        return pd.DataFrame(
            {"model": [self.model], "n": [0], "pinball": [float("nan")]}
        )

    def predict_quantiles(
        self, data=None, *, model=None, models=None
    ) -> pd.DataFrame:
        """Forecasts again, on newer rows or with other models."""
        if data is None and models is None and model in (None, self.model):
            return self.future.copy()
        choices = tuple(self._models)
        if model is not None and model not in choices:
            known = ", ".join(choices)
            raise ValueError(
                f"Unknown model {model!r}. Series that are too short for a "
                f"test have {known}"
            )
        names = selection.quantiles(choices, self.model, model, models)
        if data is None:
            data = self._settings[0]
        recipes = {name: self._models[name] for name in names}
        return _run(data, recipes, self._settings[1:])


def _run(data, recipes, settings):
    """Trains the models on all rows and forecasts the next dates."""
    source = _quantile_series.read(data)
    _, rows, _ = candidates.run(source, recipes, *settings, predict=True)
    return candidates.ordered(rows, recipes)


def fit(source, models, preset, schedule) -> Untested:
    """Chooses the preferred model, or the baseline if there is none."""
    levels, options, policy = plans.config(**dict(schedule, windows=1))
    lineup = candidates.lineup(
        models, levels, preset, options=options, data=source.frame
    )
    name = _preferred.settle(policy["prefer"], lineup, preset) or BASELINE
    lineup.setdefault(BASELINE, baseline_quantiles(quantiles=levels))
    settings = (levels, options, {}, policy)
    future = _run(source, {name: lineup[name]}, settings)
    return Untested(name, future, lineup, (source.frame, *settings))
