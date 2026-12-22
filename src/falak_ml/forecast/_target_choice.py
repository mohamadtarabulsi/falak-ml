# SPDX-License-Identifier: SUL-1.0
"""Chooses on past dates whether a pooled model learns levels or changes.

Only the default lineup uses it. Presets always learn changes, unless inputs are
known ahead.
"""

from collections import abc
import dataclasses
from typing import Any

import pandas as pd

from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _objective
from falak_ml.forecast import _origins
from falak_ml.forecast import _predictor_stages as layers
from falak_ml.forecast import _target_change

# A model learns changes only for a clear gain over all validation dates.
_GAIN = 0.03
_MARK = "change of "


@dataclasses.dataclass(frozen=True)
class Choice:
    """Validates models and keeps the better target of each pooled one.

    Attributes:
        validate: Returns the past forecasts of some models by name.
        replay: Does the same for the origins in the argument cutoffs.
        objective: Ranks the forecasts.
        candidates: All models by name. A model that does better on changes
            replaces the one given for the same name.
        period: Length of a season, which a change then covers.
    """

    validate: abc.Callable
    replay: abc.Callable
    objective: _objective.Objective
    candidates: dict[str, Any]
    period: int = 1

    def _keep(self, models, levels, changes, gain) -> dict[str, Any]:
        """Selects the models whose changes lower the loss by over gain."""
        marked = changes.assign(model=_MARK + changes["model"])
        board = self.objective.leaderboard(
            pd.concat([levels, marked], ignore_index=True)
        )
        losses = board.set_index("model")[self.objective.keys[0]]
        return {
            name: model
            for name, model in models.items()
            if losses[_MARK + name] < (1 - gain) * losses[name]
        }

    def _better(self, models, rows, first) -> tuple[dict, pd.DataFrame]:
        """Tries changes on the first dates, then on every date if better."""
        pairs = first[["unique_id", "origin"]].drop_duplicates()
        start = _origins.Requests(pd.MultiIndex.from_frame(pairs), frozenset())
        early = self.replay(models, cutoffs=start)
        models = self._keep(models, first, early, 0)
        if not models:
            return {}, early
        changes = self.validate(models)
        return self._keep(models, rows, changes, _GAIN), changes

    def __call__(self, lineup: abc.Mapping[str, Any]) -> pd.DataFrame:
        """Returns the past forecasts of every model with its better target."""
        rows = self.validate(lineup)
        origins = rows.groupby("unique_id")["origin"]
        first = rows[rows["origin"] == origins.transform("min")]
        models = {
            name: _target_change.apply(
                model, _target_change.reach(model, self.period)
            )
            for name, model in lineup.items()
            if _target_change.supported(model)
        }
        # One date is too little evidence to leave the usual target.
        if not models or len(first) == len(rows):
            return rows
        try:
            models, changes = self._better(models, rows, first)
        except errors.EstimatorFailure:
            # The same model already works on levels.
            return rows
        self.candidates.update(models)
        blocks = layers.frames(rows)
        better = layers.frames(changes)
        blocks.update((name, better[name]) for name in models)
        return pd.concat(blocks.values(), ignore_index=True)
