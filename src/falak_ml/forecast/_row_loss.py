# SPDX-License-Identifier: SUL-1.0
"""Rank predictors by losses that need more than two aligned columns."""

import dataclasses
import functools
import typing

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import _balanced
from falak_ml.forecast import _lead_weights
from falak_ml.forecast import _objective
from falak_ml.forecast import _short_gaps
from falak_ml.forecast import _validation
from falak_ml.forecast import scoring
from falak_ml.forecast.calendar_lags import seasonal_period

Loss = typing.Callable[[pd.DataFrame], typing.Any]
Metric = _objective.Metric | Loss

SCALED = ("mase", "rmsse")
_ROOTS = ("rmsle", "rmsse")
NAMES = ("mape", *SCALED, "rmsle", "wcd")


def mean(rows: pd.DataFrame, horizon_weight, name: str, loss: Loss) -> float:
    """Applies the configured lead weights to one candidate's losses.

    The loss sees every lead, because a running total needs the errors of
    earlier leads even if they have no weight of their own.
    """
    weights = _lead_weights.row_weights(rows, horizon_weight)
    values = loss(rows.copy())
    shape, expected = np.shape(values), (len(rows),)
    if shape != expected:
        found = f"shape {shape}" if shape else values
        raise ValueError(
            f"Return one number per row: {name} gave {found} instead of"
            f" shape {expected}"
        )
    if not isinstance(values, pd.Series):
        values = np.asanyarray(values)
    elif not values.index.equals(rows.index):
        raise ValueError(f"Expected matching index from {name}")
    if weights is not None:
        # A loss may be undefined on a lead that does not count.
        counted = weights > 0
        values, weights = values[counted], weights[counted]
    if np.asarray(values).dtype.kind == "b":
        values = np.asanyarray(values).astype(float)
    values = _arrays.numeric(values, (len(values),), name)
    scale = max(np.abs(values).max(), 1.0)
    return float(_lead_weights.mean(values / scale, weights) * scale)


def _mape(rows):
    """Reports percentage points, which a zero target leaves undefined."""
    actual = rows["actual"].abs()
    if (actual == 0).any():
        raise ValueError("mape needs nonzero targets. Try smape or wape")
    return 100 * (rows["prediction"] - rows["actual"]).abs() / actual


def _rmsle(rows):
    """Squares log errors, treating a negative forecast as zero."""
    if (rows["actual"] < 0).any():
        raise ValueError("rmsle needs nonnegative targets")
    point = rows["prediction"].clip(lower=0)
    return (np.log1p(point) - np.log1p(rows["actual"])) ** 2


def _wcd(rows):
    """Compares running totals within each forecast window."""
    order = rows.sort_values("horizon", kind="stable")
    error = order["prediction"] - order["actual"]
    totals = error.groupby([order["unique_id"], order["origin"]]).cumsum()
    return totals.abs().reindex(rows.index)


_LOSSES = {"mape": _mape, "rmsle": _rmsle, "wcd": _wcd}


def _seasonal(rows, scale, power):
    """Divides errors by the typical seasonal change of each series."""
    error = rows["prediction"] - rows["actual"]
    return (error / scale.loc[rows.index]).abs() ** power


def seasonal_scales(history: pd.DataFrame, period: int, metric: str) -> dict:
    """Averages each series' seasonal changes, omitting series without any."""
    observed = history["y"]
    if _short_gaps.FILLED in history:
        observed = observed.mask(history[_short_gaps.FILLED])
    change = observed.groupby(history["unique_id"], sort=False).diff(period)
    power = 2 if metric == "rmsse" else 1
    sizes = (change.abs() ** power).groupby(history["unique_id"]).mean()
    sizes = sizes[sizes > 0] ** (1 / power)
    return {str(name): float(size) for name, size in sizes.items()}


@dataclasses.dataclass(frozen=True)
class RowObjective(_objective.PredictorObjective):
    """Adds scaled, relative and running-total errors and user functions.

    Attributes:
        period: Observations per season for mase and rmsse.
        scales: Seasonal changes by series, fixed when a predictor is fitted.
    """

    period: int | None = None
    scales: dict[str, float] | None = None

    _metrics = (*_objective.PredictorObjective._metrics, *NAMES)
    _others = "a Ranking or a function"

    def __post_init__(self):
        super().__post_init__()
        if self.period is not None:
            _validation.positive(self.period, "metric_period")
            if self.metric not in SCALED:
                raise ValueError("metric_period applies to mase and rmsse")

    @property
    def by_row(self) -> bool:
        """Whether the metric reads complete forecast rows."""
        return callable(self.metric) or self.metric in NAMES

    @property
    def column(self) -> str:
        """Names the leaderboard column holding the metric."""
        return "loss" if callable(self.metric) else self.metric

    def _supported(self) -> bool:
        return callable(self.metric) or super()._supported()

    def fitted(self, history: pd.DataFrame, freq: str) -> "RowObjective":
        """Measures the seasonal change of every series in the history."""
        if self.metric not in SCALED:
            return self
        period = self.period or seasonal_period(freq)
        scales = seasonal_scales(history, period, self.metric)
        return dataclasses.replace(self, scales=scales)

    def extended(self, history: pd.DataFrame, freq: str) -> "RowObjective":
        """Measures new series as well and keeps the scales fixed by fit."""
        result = self.fitted(history, freq)
        if not self.scales:
            return result
        scales = self.scales | result.scales
        return dataclasses.replace(result, scales=scales)

    def _scaled(self, rows):
        """Divides by the seasonal change, dropping series that never move."""
        if self.scales is None:
            raise ValueError(f"Fit the predictor before scoring {self.metric}")
        scale = rows["unique_id"].astype(str).map(self.scales)
        kept = rows[scale.notna()]
        if kept.empty:
            raise ValueError(
                f"{self.metric} needs a series that changes over a season"
            )
        return kept, scale[scale.notna()]

    def score(self, rows: pd.DataFrame) -> float:
        """Computes the metric for one model's forecast rows."""
        loss = _LOSSES.get(self.column, self.metric)
        if self.metric in NAMES and self.metric != "wcd":
            # Some targets leave these undefined, so read only what counts.
            rows = _lead_weights.supported(rows, self.horizon_weight)
        if self.metric in SCALED:
            rows, scale = self._scaled(rows)
            power = 2 if self.metric == "rmsse" else 1
            loss = functools.partial(_seasonal, scale=scale, power=power)
        result = mean(rows, self.horizon_weight, self.column, loss)
        return result**0.5 if self.metric in _ROOTS else result

    def average(self, point, actual, groups):
        """Scores a trial blend on the rows shared by every candidate."""
        if not self.by_row:
            return super().average(point, actual, groups)
        return self.score(groups.rows.assign(prediction=point))

    def table(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Adds the metric to the usual point errors of every model."""
        if not self.by_row:
            return super().table(rows)
        board = scoring.scores(
            rows, direction=self.track, horizon_weight=self.horizon_weight
        )
        groups = rows.groupby("model", sort=False)
        board[self.column] = [
            self.score(groups.get_group(model)) for model in board["model"]
        ]
        return board


def encode(objective: _objective.Objective) -> dict:
    """Lists settings for an archive, omitting those older releases lack."""
    settings = dataclasses.asdict(objective)
    for name in ("period", "scales"):
        if settings.get(name) is None:
            settings.pop(name, None)
    return settings


def decode(settings: dict, horizon_weight) -> RowObjective:
    """Restores an objective, checking every stored setting."""
    known = {field.name for field in dataclasses.fields(RowObjective)}
    required = known - {"period", "scales"}
    if not required <= set(settings) <= known:
        raise ValueError(f"Expected objective settings {sorted(known)}")
    metric = settings["metric"]
    if isinstance(metric, dict):
        metric = _balanced.Ranking(**metric)
    scales = settings.get("scales")
    if scales is not None and not all(
        isinstance(size, float) and 0 < size < np.inf
        for size in scales.values()
    ):
        raise ValueError("Expected positive scales")
    return RowObjective(
        **dict(settings, metric=metric, horizon_weight=horizon_weight)
    )


def completed(config, history: pd.DataFrame):
    """Measures the scales that older files with integer steps lack."""
    return config if config.objective.scales else config.scaled(history)
