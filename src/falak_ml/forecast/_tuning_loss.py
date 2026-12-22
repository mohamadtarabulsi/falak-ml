# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Nixtla MLForecast 1.1.0, Apache License 2.0.
# Source: mlforecast/optimization.py (mlforecast_objective).
# Modified to score released rows by origin, isolate callback inputs, check
# finite scalar results and report loss alongside the standard diagnostics.
"""Score each forecast origin against its own published training history."""

from collections import abc
import dataclasses
import math
import numbers
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import panel
from falak_ml.forecast import scoring


def _scalar(value: Any) -> float:
    """Check a fold result before it can reach a ranking or sampler."""
    try:
        if isinstance(value, numbers.Real) and not isinstance(
            value, (bool, np.timedelta64)
        ):
            result = float(value)
            if math.isfinite(result):
                return result
    except OverflowError:
        pass
    raise ValueError("loss must return one finite real number per origin")


def _mean(values: list[float]) -> float:
    """Average near-limit losses without overflowing the intermediate sum."""
    scale = max(map(abs, values)) or 1.0
    return math.fsum(value / scale for value in values) / len(values) * scale


@dataclasses.dataclass(frozen=True, eq=False)
class FoldLoss:
    """A per-origin loss with equal weight for every nonempty origin."""

    loss: abc.Callable
    data: panel.Panel
    horizon: int
    max_history: int | None
    track = False

    @property
    def keys(self) -> list[str]:
        """Return the objective for search and early stopping."""
        return ["loss"]

    def leaderboard(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Call the user's loss after release filtering and before ranking."""
        board = scoring.scores(rows)
        loss = self.loss
        costs = {model: [] for model in board["model"]}
        for origin, fold in rows.groupby("origin", sort=True):
            train, _ = self.data.window(
                origin,
                self.horizon,
                max_history=self.max_history,
                include_releases=True,
            )
            for model, forecasts in fold.groupby("model", sort=False):
                result = forecasts.reset_index(drop=True).copy()
                loss_fn_kwargs: dict[str, Any] = {"train_df": train.copy()}
                metric = loss(result, **loss_fn_kwargs)
                costs[model].append(_scalar(metric))
        board["loss"] = [_mean(values) for values in costs.values()]
        return board.sort_values(self.keys, kind="stable", ignore_index=True)
