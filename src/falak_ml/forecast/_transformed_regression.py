# SPDX-License-Identifier: SUL-1.0
"""Applies fitted transformations as observations arrive."""

from collections import abc
import dataclasses
import functools
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _polars_bands
from falak_ml.forecast import _prediction_hooks as hooks
from falak_ml.forecast import _target_power
from falak_ml.forecast import _target_steps
from falak_ml.forecast import _transformed_feedback as feedback
from falak_ml.forecast import _validation
from falak_ml.forecast import transforms
from falak_ml.forecast._fitted_model import FittedRegression
from falak_ml.forecast._polars_bands import Levels
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.polars_horizon import Horizon
from falak_ml.forecast.transforms import _restore

_KEYS = ["unique_id", "ds"]


def _restore_global(frame: pd.DataFrame, transformer: Any) -> pd.DataFrame:
    """Applies the final inverse transform and checks for overflow."""
    values = frame["prediction"].to_numpy()
    if transformer is not None:
        frame["prediction"] = _target_power.column(
            transformer.inverse_transform, values
        )
    elif not np.isfinite(values).all():
        raise ValueError("Expected finite restored predictions")
    return frame


@dataclasses.dataclass
class TransformedRegression:
    """Forecasts and updates with the fitted target transformation frozen."""

    _inner: FittedRegression
    _states: dict[str, transforms._State]
    _transformer: Any
    _last: dict[str, float]
    _recipe: transforms._Transform
    _selected: tuple[int, ...] = ()

    @property
    def retained_history(self) -> int:
        """Returns the number of transformed observations in the lag buffer."""
        return self._inner.retained_history

    @property
    def origin(self) -> pd.Timestamp:
        """Returns the first period after the latest observations."""
        return self._inner.origin

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Returns the estimator inputs in training order."""
        return self._inner.feature_names

    @property
    def training_rows(self) -> tuple[int, ...]:
        """Returns eligible training counts after differencing."""
        return self._inner.training_rows

    @property
    def categories(self) -> dict[str, tuple[str | int, ...]]:
        """Returns the static category vocabulary."""
        return self._inner.categories

    def _limit(self, horizon: int | None) -> int | None:
        """Truncates a dense forecast at its last requested lead."""
        if not self._selected or horizon is None:
            return horizon
        steps = _validation.positive(horizon, "horizon")
        if steps < self._selected[0]:
            raise ValueError("No fitted leads within requested horizon")
        if steps > self._selected[-1]:
            raise ValueError("Requested horizon exceeds fitted direct leads")
        return max(lead for lead in self._selected if lead <= steps)

    def _restrict(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Keeps requested leads after restoring intermediate levels."""
        if self._selected:
            rows = rows[rows["horizon"].isin(self._selected)]
        return rows.reset_index(drop=True)

    def make_future_dataframe(self, horizon: int | None = None) -> pd.DataFrame:
        """Returns IDs and dates needed by predict."""
        return self._inner.make_future_dataframe(self._limit(horizon))

    def get_missing_future(
        self, future: DataSource, horizon: int | None = None
    ) -> pd.DataFrame:
        """Finds missing rows in a proposed future table."""
        return self._inner.get_missing_future(future, self._limit(horizon))

    def subset(self, ids: abc.Sequence[str | int]) -> "TransformedRegression":
        """Selects series with independent lag and difference state."""
        # pylint: disable=protected-access
        subset = self._inner.subset(ids)
        return dataclasses.replace(
            self,
            _inner=subset,
            _states={key: self._states[key] for key in subset._ids},
            _last={key: self._last[key] for key in subset._ids},
        )

    def transfer(self, history: DataSource) -> "TransformedRegression":
        """Initializes new IDs with fixed weights and released observations.

        Local powers, scale and differences are calibrated on the new IDs.
        A shared target transformer keeps its original fitted parameters.
        The new forecast origin cannot precede the source origin.
        """
        # pylint: disable=protected-access
        frame = self._inner._schema.history(history)
        source = frame
        if self._transformer is not None:
            values = _target_power.column(
                self._transformer.transform, frame["y"].to_numpy()
            )
            source = frame.assign(y=values)
        transformed, applied = _prepare(
            frame, source, self._transformer, self._recipe, self._inner._leads
        )
        applied = dataclasses.replace(applied, selected=self._selected)
        return applied.wrap(self._inner._transfer_frame(transformed))

    def replace_history(self, history: DataSource) -> "TransformedRegression":
        """Rebuild differencing anchors and lags using fixed training scales.

        Supply a complete replacement for every current ID ending on or
        after the latest observation. Include the initial observations
        needed for differencing and the full prefix for unbounded windows.
        """
        # pylint: disable=protected-access
        frame = self._inner._schema.history(history)
        if tuple(frame["unique_id"].unique()) != self._inner._ids:
            raise ValueError("Expected exactly the current series IDs")
        chunks = []
        states = {}
        last = {}
        with np.errstate(over="ignore", invalid="ignore"):
            for key, part in frame.groupby("unique_id", sort=False):
                state = self._states[key]
                targets = part["y"].to_numpy()
                last[key] = float(targets[-1])
                values = feedback.levels(state, targets, self._transformer, key)
                anchors = []
                for index, previous in enumerate(state.anchors, 1):
                    lag = len(previous)
                    if len(values) <= lag:
                        raise ValueError("Too little history for differencing")
                    anchors.append(values[-lag:].copy())
                    values = _target_steps.forward(
                        state.stages, index, values[lag:] - values[:-lag]
                    )
                values = (values - state.center) / state.spread
                if not np.isfinite(values).all():
                    raise ValueError("Expected finite transformed targets")
                chunks.append(part.tail(len(values)).assign(y=values))
                states[key] = dataclasses.replace(state, anchors=anchors)
        inner = self._inner._replace_frame(pd.concat(chunks, ignore_index=True))
        return dataclasses.replace(
            self, _inner=inner, _states=states, _last=last
        )

    def fitted_values(
        self, *, horizon: Horizon = None, levels: Levels = None
    ) -> pd.DataFrame:
        """Returns FittedRegression.fitted_values in observed target units."""
        rows = self._restrict(self._inner.fitted_values())
        return _polars_bands.in_pandas(rows, horizon, levels)

    def predict(
        self,
        horizon: int | None = None,
        *,
        future: DataSource | None = None,
        before_predict: hooks.Before | None = None,
        after_predict: hooks.After | None = None,
    ) -> pd.DataFrame:
        """Restores each forecast path in original units.

        The input hook sees transformed lag features. The output hook sees
        original target units and must preserve the ID, date and lead index.
        Recursive models feed the adjusted targets into later steps.
        """
        horizon = self._limit(horizon)
        rows = self._forecast(
            functools.partial(self._inner.predict, horizon, future=future),
            before_predict,
            after_predict,
        )
        return self._restrict(rows)

    def _predict_frame(
        self,
        inputs: pd.DataFrame,
        leads: abc.Sequence[int],
        dates: pd.DatetimeIndex,
        before_predict: hooks.Before | None,
        after_predict: hooks.After | None,
    ) -> pd.DataFrame:
        """Restores predictions on a grid already checked by the runner."""
        # pylint: disable=protected-access
        return self._forecast(
            functools.partial(self._inner._predict_frame, inputs, leads, dates),
            before_predict,
            after_predict,
        )

    def _forecast(
        self,
        predict: abc.Callable[..., pd.DataFrame],
        before_predict: hooks.Before | None,
        after_predict: hooks.After | None,
    ) -> pd.DataFrame:
        """Applies feedback and inversion identically on both forecast paths."""
        # pylint: disable=protected-access
        callback = None
        if after_predict is not None:
            callback = feedback.Feedback(
                after_predict,
                self._states,
                self._transformer,
                self._inner._model.strategy,
            )
        frame = predict(before_predict=before_predict, after_predict=callback)
        frame["reference"] = frame["unique_id"].map(self._last)
        if callback is not None:
            frame["prediction"] = callback.predictions()
            return frame
        with np.errstate(invalid="ignore", over="ignore"):
            frame = _restore(frame, self._states)
            return _restore_global(frame, self._transformer)

    def update(self, new_data: DataSource) -> "TransformedRegression":
        """Advances all series without refitting transformations."""
        # pylint: disable=protected-access
        return self._advance(self._inner._schema.history(new_data))

    def _advance(self, frame: pd.DataFrame) -> "TransformedRegression":
        """Consumes released observations checked by the schema or a panel."""
        # pylint: disable=protected-access
        groups = frame.groupby("unique_id", sort=False)
        if set(groups.indices) != set(self._states):
            raise ValueError("Expected updates for every fitted ID")
        states = {}
        last = {}
        values = np.empty(len(frame))
        with np.errstate(invalid="ignore", over="ignore"):
            for key, positions in groups.indices.items():
                state = self._states[key]
                targets = frame["y"].to_numpy()[positions]
                last[key] = targets[-1]
                level = feedback.levels(state, targets, self._transformer, key)
                states[key], values[positions] = feedback.advance(state, level)
        self._inner._advance(frame.assign(y=values))
        self._states = states
        self._last = last
        return self


def _undo_differences(
    rows: pd.DataFrame,
    state: transforms._State,
    targets: pd.Series,
    transformer: Any,
) -> np.ndarray:
    """Reconstructs each path using observations strictly before its origin."""
    predictions = rows["prediction"].to_numpy() * state.spread + state.center
    if not state.anchors:
        return predictions
    levels = feedback.levels(state, targets.to_numpy(), transformer)
    offsets = targets.index.get_indexer(rows["ds"])
    anchors = []
    for index, anchor in enumerate(state.anchors, 1):
        lag = len(anchor)
        anchors.append(levels[offsets - lag])
        levels = _target_steps.forward(
            state.stages, index, levels[lag:] - levels[:-lag]
        )
        offsets -= lag
    origin = rows["origin"]
    lead = rows["horizon"]
    keys = pd.MultiIndex.from_arrays((origin, lead))
    for index in range(len(anchors), 0, -1):
        anchor = state.anchors[index - 1]
        observed = anchors[index - 1]
        if state.stages:
            keep = ~np.isnan(predictions)
            predictions[keep] = _target_steps.inverse(
                state.stages, index, predictions[keep]
            )
        lag = len(anchor)
        first = lead.to_numpy() <= lag
        predictions[first] += observed[first]
        previous = pd.MultiIndex.from_arrays((origin, lead - lag))
        indices = keys.get_indexer(previous)
        for step in np.sort(lead.unique()):
            if step <= lag:
                continue
            mask = lead.to_numpy() == step
            positions = indices[mask]
            predictions[mask] += np.where(
                positions < 0, np.nan, predictions[positions]
            )
    return predictions


@dataclasses.dataclass(frozen=True)
class Applied:
    """Retains original observations until a prepared fold is fitted."""

    targets: pd.Series
    states: dict[str, transforms._State]
    transformer: Any
    recipe: transforms._Transform
    selected: tuple[int, ...] = ()

    def actual(self, frame: pd.DataFrame) -> np.ndarray:
        """Looks up original observations by series and date."""
        keys = pd.MultiIndex.from_frame(frame[_KEYS])
        return self.targets.reindex(keys).to_numpy()

    def _fitted(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Restores diagnostics whose required earlier leads are available."""
        actual = self.actual(frame)
        predictions = np.empty(len(actual))
        for key, positions in frame.groupby("unique_id").indices.items():
            state = self.states[key]
            levels = _undo_differences(
                frame.iloc[positions],
                state,
                self.targets.loc[key],
                self.transformer,
            )
            # A direct lead can be eligible when a required earlier
            # prediction was unavailable. Omit these incomplete paths.
            keep = ~np.isnan(levels)
            predictions[positions[~keep]] = np.nan
            predictions[positions[keep]] = state.restore_levels(levels[keep])
        rows = frame.assign(actual=actual, prediction=predictions)
        return _restore_global(
            rows.dropna(subset=["prediction"]), self.transformer
        )

    def wrap(self, inner: FittedRegression) -> TransformedRegression:
        """Drops training history after restoring diagnostics."""
        # pylint: disable=protected-access
        if inner._fitted is not None:
            inner._fitted = self._fitted(inner._fitted)
        last = self.targets.groupby(level="unique_id").last().to_dict()
        return TransformedRegression(
            inner,
            self.states,
            self.transformer,
            last,
            self.recipe,
            self.selected,
        )


def prepare(
    frame: pd.DataFrame, recipe: transforms._Transform, leads: abc.Sequence[int]
) -> tuple[pd.DataFrame, Applied]:
    """Fits the recipe, keeping ragged starts and release constraints."""
    source, transformer = _target_power.fit_global(recipe.transformer, frame)
    return _prepare(frame, source, transformer, recipe, leads)


def _prepare(
    frame: pd.DataFrame,
    source: pd.DataFrame,
    transformer: Any,
    recipe: transforms._Transform,
    leads: abc.Sequence[int],
) -> tuple[pd.DataFrame, Applied]:
    """Fits only the local steps on an already globally transformed panel."""
    if "available_at" in source:
        source = source.assign(
            available_at=source.groupby("unique_id")["available_at"].cummax()
        )
    # pylint: disable=protected-access
    transformed, states = recipe._fit(source, align=False)
    if len(leads) != leads[-1] and any(s.anchors for s in states.values()):
        raise ValueError("Differencing requires consecutive leads from one")
    return transformed, Applied(
        frame.set_index(_KEYS)["y"],
        states,
        transformer,
        dataclasses.replace(recipe, transformer=None),
    )
