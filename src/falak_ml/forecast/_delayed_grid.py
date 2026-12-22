# SPDX-License-Identifier: SUL-1.0
"""Fits pooled models at an explicit issue time using released labels."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _calendar_errors
from falak_ml.forecast import _horizon_features
from falak_ml.forecast import _input_scales as input_scales
from falak_ml.forecast import _ragged
from falak_ml.forecast import _refit_schedule
from falak_ml.forecast import _staggered_training as training
from falak_ml.forecast import _validation
from falak_ml.forecast.data import read_data
from falak_ml.forecast.fitted import FittedRegression
from falak_ml.forecast.panel import _calendar, _normalize, _timestamps
from falak_ml.forecast.regression import _Regression


@dataclasses.dataclass(frozen=True)
class History:
    """Keeps only the observed prefix and its release times for refitting."""

    history: pd.DataFrame
    recipe: _Regression
    origin: pd.Timestamp
    horizon: int
    schema: _ragged.Schema
    sample_weight: str | None
    bridges: pd.Series

    @property
    def latest(self):
        """Returns the last usable observation in each series."""
        return self.history.drop_duplicates("unique_id", keep="last").set_index(
            "unique_id"
        )

    @property
    def observations(self):
        """Returns dated inputs without internal training columns."""
        return self.history.drop(columns=["origin", "released_at", "n_train"])

    def options(self):
        """Returns the fitted data conventions for subsequent calls."""
        return dict(
            freq=self.schema.freq,
            known=self.schema.known,
            static=self.schema.static,
            categorical=tuple(key for key, _ in self.schema.vocabulary),
            past=self.schema.past,
            sample_weight=self.sample_weight,
            known_by_horizon=dict(self.schema.known_by_horizon),
            horizon=self.horizon,
        )


@dataclasses.dataclass(frozen=True)
class State:
    """Pairs forecast grids and models trained at the same issue time."""

    grid: History
    members: dict[int, FittedRegression]


def _released(data, origin, freq, previous):
    """Uses only dates to identify the released prefix before reading values."""
    source = read_data(data).reset_index(drop=True)
    if not {"y", "available_at"}.issubset(source):
        raise ValueError("Expected y and available_at in delayed history")
    keys = _normalize(source.assign(y=0.0), ())
    source["unique_id"] = keys["unique_id"]
    source["ds"] = keys["ds"]
    source["available_at"] = _timestamps(source["available_at"])
    if previous is not None:
        if origin <= previous.origin:
            raise ValueError("Update origin must advance")
        if not source["unique_id"].isin(previous.bridges.index).all():
            raise ValueError("Updates must use fitted IDs")
        source = pd.concat([previous.observations, source], ignore_index=True)
    if (source["ds"] >= origin).any():
        raise ValueError("History dates must be strictly before origin")
    if (source["available_at"] < source["ds"]).any():
        raise ValueError("Expected ds <= available_at")
    source = source.sort_values(["unique_id", "ds"])
    grouped = source.groupby("unique_id", sort=False)
    for key, rows in grouped:
        dates = _calendar(rows["ds"].iloc[0], len(rows), freq)
        if not np.array_equal(rows["ds"], dates):
            raise _calendar_errors.broken(key, rows["ds"], dates)
    # A later release cannot fill a gap left by an earlier missing target.
    released = grouped["available_at"].cummax() < origin
    if source.loc[released, "unique_id"].nunique() != grouped.ngroups:
        raise ValueError("Expected released observations for every ID")
    return source.loc[released].reset_index(drop=True)


def prepare(
    data,
    model,
    *,
    origin,
    horizon,
    freq,
    known,
    static,
    categorical,
    past,
    sample_weight,
    known_by_horizon,
    previous=None,
):
    """Checks the fit and update contracts on a common release calendar."""
    if not isinstance(model, _Regression):
        raise TypeError("Expected a forecast.regression model")
    horizon = _validation.positive(horizon, "horizon")
    origin = _timestamps(pd.Series([origin], name="origin")).iloc[0]
    source = _released(data, origin, freq, previous)
    frame, schema = _ragged.checked_history(
        source,
        freq,
        known,
        static,
        categorical,
        past,
        sample_weight=sample_weight,
    )
    if schema.known and (frame["known_at"] >= origin).any():
        raise ValueError("known_at must be strictly before origin")
    plan = _horizon_features.normalize(
        known_by_horizon, schema.known, range(1, horizon + 1), model.strategy
    )
    schema = dataclasses.replace(schema, known_by_horizon=plan)
    latest = frame.drop_duplicates("unique_id", keep="last").set_index(
        "unique_id"
    )
    if (latest["n_train"] < model.spec.width).any():
        raise ValueError("Insufficient released history for model lags")
    bridges = training.gaps(latest, origin, freq)
    longest = int(bridges.max()) + horizon
    if longest > 1_000_000:
        raise ValueError("Delay plus horizon exceeds supported lead range")
    if model.strategy == "recursive" and schema.past and longest > 1:
        raise ValueError("Use direct or stacked forecasts with past features")
    return History(
        frame, model, origin, horizon, schema, sample_weight, bridges
    )


def train(grid: History) -> State:
    """Shares the historical simulation's issue-time training algorithm."""
    # pylint: disable=protected-access
    history, fields = training.prefix(
        grid.history, grid.schema, grid.origin, grid.recipe.spec.width
    )
    history, fields = input_scales.prepare(grid.recipe, history, fields)
    cadence = _refit_schedule.Schedule(True)
    cadence.start()
    members = dict(
        training.fit_pools(
            history,
            fields,
            grid.schema,
            grid.latest,
            grid.bridges,
            grid.recipe,
            grid.horizon,
            grid.sample_weight,
            cadence,
        )
    )
    return State(grid, members)
