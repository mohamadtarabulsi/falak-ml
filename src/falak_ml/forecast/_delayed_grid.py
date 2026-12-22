# SPDX-License-Identifier: SUL-1.0
"""Fits pooled models at an explicit issue time using released labels."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _calendar_errors
from falak_ml.forecast import _horizon_features
from falak_ml.forecast import _input_scales as input_scales
from falak_ml.forecast import _panel_numbers
from falak_ml.forecast import _ragged
from falak_ml.forecast import _refit_schedule
from falak_ml.forecast import _staggered_training as training
from falak_ml.forecast import _validation
from falak_ml.forecast import _versions
from falak_ml.forecast.data import read_data
from falak_ml.forecast.fitted import FittedRegression
from falak_ml.forecast.panel import _calendar, _column
from falak_ml.forecast.panel import _normalize, _timestamps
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
    observations: pd.DataFrame

    @property
    def latest(self):
        """Returns the last usable observation in each series."""
        return self.history.drop_duplicates("unique_id", keep="last").set_index(
            "unique_id"
        )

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


def _numbers(source: pd.DataFrame, held: pd.DataFrame) -> pd.DataFrame:
    """Reads the text of a file as numbers, like the rows a fit holds."""
    names = held.select_dtypes(float).columns.intersection(source.columns)
    for name in names:
        filled = source[name].notna() & source[name].ne("")
        numbers = _panel_numbers.numeric_column(source.loc[filled, name])
        source[name] = numbers.reindex(source.index)
    return source


def _released(data, origin, freq, previous, known):
    """Uses only dates to identify the released prefix before reading values.

    Returns the rows of every date up to the first pending one. A date can
    have several versions. The first release decides whether it is pending.
    A later version whose y is still pending keeps only its known inputs.
    """
    source = read_data(data).reset_index(drop=True)
    if not {"y", "available_at"}.issubset(source):
        raise ValueError("Expected y and available_at in delayed history")
    keys = _normalize(source.assign(y=0.0), ())
    source["unique_id"] = keys["unique_id"]
    source["ds"] = keys["ds"]
    source["available_at"] = _column(
        source["available_at"], source, _timestamps
    )
    if previous is not None:
        if origin <= previous.origin:
            raise ValueError("Update origin must advance")
        if not source["unique_id"].isin(previous.bridges.index).all():
            raise ValueError("Updates must use fitted IDs")
        held = previous.observations
        source = _numbers(source, held)
        columns = held.columns.intersection(source.columns)
        # A file sent again repeats rows that the fit already holds.
        again = pd.MultiIndex.from_frame(source[columns]).isin(
            pd.MultiIndex.from_frame(held[columns])
        )
        source = pd.concat([held, source[~again]], ignore_index=True)
    if (source["ds"] >= origin).any():
        raise ValueError("History dates must be strictly before origin")
    _calendar_errors.released(source)
    source = source.sort_values(["unique_id", "ds", "available_at"])
    first = source.drop_duplicates(["unique_id", "ds"])
    grouped = first.groupby("unique_id", sort=False)
    for key, rows in grouped:
        dates = _calendar(rows["ds"].iloc[0], len(rows), freq)
        if not np.array_equal(rows["ds"], dates):
            raise _calendar_errors.broken(key, rows["ds"], dates)
    # A later release cannot fill a gap left by an earlier missing target.
    released = first[grouped["available_at"].cummax() < origin]
    ends = released.groupby("unique_id")["ds"].max()
    if len(ends) != grouped.ngroups:
        raise ValueError("Expected released observations for every ID")
    source = source[source["ds"] <= source["unique_id"].map(ends)]
    pending = source["available_at"] >= origin
    if not known:
        return source[~pending].reset_index(drop=True)
    return source.assign(y=source["y"].mask(pending)).reset_index(drop=True)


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
    source, versions = _versions.split(
        _released(data, origin, freq, previous, known),
        _ragged.names(known),
        _ragged.released(past, sample_weight),
    )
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
    observations = _versions.table(
        versions,
        frame.drop(columns=["origin", "released_at", "n_train"]),
        origin,
    )
    frame = _versions.asof(versions, frame, origin)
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
        frame,
        model,
        origin,
        horizon,
        schema,
        sample_weight,
        bridges,
        observations,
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
