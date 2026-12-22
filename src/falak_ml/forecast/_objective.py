# SPDX-License-Identifier: SUL-1.0
"""Shared validation loss for ranking, selecting and blending forecasts."""

import dataclasses
import math
import numbers

import numpy as np
import pandas as pd

from falak_ml.forecast import _balanced
from falak_ml.forecast import _lead_weights
from falak_ml.forecast import ranking
from falak_ml.forecast import scoring

Metric = str | _balanced.Ranking


@dataclasses.dataclass(frozen=True)
class Objective:
    """Value error, optionally combined with a cost per wrong direction."""

    direction: bool = False
    metric: Metric = "mae"
    direction_penalty: float | None = None
    horizon_weight: tuple[float, ...] | None = None

    _metrics = ("mae", "smape")
    _others = "or a Ranking"

    def __post_init__(self):
        if not isinstance(self.direction, bool):
            raise ValueError("direction must be a boolean")
        if isinstance(self.metric, str) and self.metric == "balanced":
            object.__setattr__(self, "metric", _balanced.Ranking())
        if self.balanced is not None:
            if self.direction or self.direction_penalty is not None:
                raise ValueError(
                    "Balanced ranking already accounts for direction"
                )
            return
        if not self._supported():
            choices = ", ".join(map(repr, (*self._metrics, "balanced")))
            raise ValueError(f"metric must be {choices}, {self._others}")
        penalty = self.direction_penalty
        if penalty is None:
            return
        if self.direction:
            raise ValueError(
                "Choose either direction=True or direction_penalty"
            )
        if (
            not isinstance(penalty, numbers.Real)
            or isinstance(penalty, bool)
            or not 0 <= penalty <= float(np.finfo(float).max)
            or not math.isfinite(penalty)
        ):
            raise ValueError("direction_penalty must be finite and nonnegative")
        object.__setattr__(self, "direction_penalty", float(penalty))

    def _supported(self) -> bool:
        return isinstance(self.metric, str) and self.metric in self._metrics

    @property
    def by_row(self) -> bool:
        """Whether the metric reads complete forecast rows."""
        return False

    @property
    def column(self) -> str:
        """Names the leaderboard column holding the metric."""
        return self.metric

    @property
    def balanced(self) -> _balanced.Ranking | None:
        """The selected combination of point errors, if specified."""
        return (
            self.metric if isinstance(self.metric, _balanced.Ranking) else None
        )

    @property
    def track(self) -> bool:
        """Whether misses must be computed and reported."""
        return (
            self.balanced is not None
            or self.direction
            or self.direction_penalty is not None
        )

    @property
    def keys(self) -> list[str]:
        """Returns leaderboard columns in descending order of priority."""
        if self.balanced is not None or self.direction_penalty is not None:
            return ["loss"]
        return ["miss_rate", self.column] if self.direction else [self.column]

    def errors(self, point, actual) -> np.ndarray:
        """Returns value errors before any direction penalty."""
        try:
            with np.errstate(over="raise", invalid="raise"):
                if self.metric == "smape":
                    return scoring.percentage_errors(point, actual)
                return np.abs(point - actual)
        except FloatingPointError as error:
            raise ValueError(
                "Validation loss exceeded numeric range"
            ) from error

    def penalized(self, means, rates):
        """Charges misses once, after averaging value errors."""
        try:
            with np.errstate(over="raise"):
                return np.add(means, self.direction_penalty * rates)
        except FloatingPointError as error:
            raise ValueError(
                "Validation loss exceeded numeric range"
            ) from error

    def value(self, point, actual, weights):
        """Computes aggregate point error before any direction penalty."""
        errors = self.errors(point, actual)
        scale = 1.0 if self.metric == "smape" else errors.max() or 1.0
        return _lead_weights.mean(errors / scale, weights) * scale

    def average(self, point, actual, groups):
        """Applies the lead weights prepared for a trial blend."""
        weights = None if groups is None else groups.weights
        return self.value(point, actual, weights)

    def loss(self, point, actual, reference, groups) -> tuple[float, float]:
        """Returns the ranking key for one complete candidate forecast."""
        if self.balanced is not None:
            components = groups.measure(point, actual, reference)
            return 0, float(components @ self.balanced.weights)
        mean = self.average(point, actual, groups)
        if not self.track:
            return 0, float(mean)
        weights = None if groups is None else groups.weights
        rate = _lead_weights.mean(
            scoring.wrong_way(point, actual, reference), weights
        )
        if self.direction:
            return float(rate), float(mean)
        return 0, float(self.penalized(mean, rate))

    def table(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Computes the point errors of every model before ranking."""
        return scoring.scores(
            rows,
            direction=self.track,
            smape=self.metric == "smape",
            horizon_weight=self.horizon_weight,
        )

    def leaderboard(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Scores observed forecasts and ranks them by validation loss."""
        if self.balanced is not None:
            return ranking.rank(
                rows, weights=self.balanced, horizon_weight=self.horizon_weight
            )
        board = self.table(rows)
        if self.direction_penalty is not None:
            board["direction_penalty"] = self.direction_penalty
            board["loss"] = self.penalized(
                board[self.column].to_numpy(), board["miss_rate"].to_numpy()
            )
        return board.sort_values(self.keys, kind="stable", ignore_index=True)


class PredictorObjective(Objective):
    """Ranks full validation panels with the same metrics used for blending."""

    _metrics = (*Objective._metrics, "rmse", "wape")

    def value(self, point, actual, weights):
        """Reduces errors over positive-weight rows of a trial blend."""
        if self.metric not in ("rmse", "wape"):
            return super().value(point, actual, weights)
        errors = self.errors(point, actual)
        scale = np.max(errors)
        if self.metric == "rmse":
            return _lead_weights.rmse(errors / (scale or 1.0), scale, weights)
        result = _lead_weights.wape(errors, actual, scale, weights)
        if not math.isfinite(result):
            raise ValueError(
                "WAPE needs a nonzero weighted absolute target sum"
            )
        return result

    def leaderboard(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Rejects undefined WAPE before assigning ranks to candidates."""
        board = super().leaderboard(rows)
        if self.metric == "wape" and board["wape"].isna().any():
            raise ValueError(
                "WAPE needs a nonzero weighted absolute target sum"
            )
        return board


def from_board(board: pd.DataFrame) -> Objective:
    """Restores the objective when scores must be recomputed."""
    if "weight_value" in board:
        weights = {}
        for name in _balanced.COMPONENTS:
            values = board["weight_" + name]
            if values.nunique(dropna=False) != 1:
                raise ValueError("Inconsistent ranking weights")
            weights[name] = values.iat[0]
        return Objective(metric=_balanced.Ranking(**weights))
    penalty = None
    if "direction_penalty" in board:
        penalty = board["direction_penalty"].iat[0]
        if not board["direction_penalty"].eq(penalty).all():
            raise ValueError("Inconsistent direction penalties")
    return Objective(
        "direction_accuracy" in board and penalty is None,
        "smape" if "smape" in board else "mae",
        penalty,
    )
