# SPDX-License-Identifier: SUL-1.0
"""Fits reusable global regressors for series with different start dates."""

from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _global_design as design
from falak_ml.forecast import _input_scales as input_scales
from falak_ml.forecast import _polars_bands
from falak_ml.forecast import _prediction_hooks as hooks
from falak_ml.forecast import _ragged, _retained, _row_errors
from falak_ml.forecast import _update_errors, _validation
from falak_ml.forecast import pooled_features
from falak_ml.forecast import transfer as _transfer
from falak_ml.forecast._polars_bands import Levels
from falak_ml.forecast.panel import _calendar
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.polars_horizon import Horizon
from falak_ml.forecast.regression import (
    _predict,
    _Regression,
    _stacked_prediction,
)

_KEYS = ["unique_id", "ds"]


@dataclasses.dataclass
class FittedRegression:
    """Forecasts with fixed weights and advances lags as observations arrive."""

    _model: _Regression
    _schema: _ragged.Schema
    _ids: tuple[str, ...]
    _leads: abc.Sequence[int]
    _estimators: tuple[Any, ...]
    _counts: tuple[int, ...]
    _context: design.Context
    _origin: pd.Timestamp
    _reference: np.ndarray
    _reserved: frozenset[str] = dataclasses.field(
        default_factory=frozenset, repr=False
    )
    _fitted: pd.DataFrame | None = dataclasses.field(default=None, repr=False)

    @property
    def retained_history(self) -> int:
        """Returns the number of lag observations stored per series."""
        return self._context.tail.shape[1]

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Returns the columns in the order used by the regressor."""
        return design.feature_names(self._model, self._schema)

    def fitted_values(
        self, *, horizon: Horizon = None, levels: Levels = None
    ) -> pd.DataFrame:
        """Returns in-sample predictions on the original target scale.

        Set fitted=True to keep these rows, one step ahead for recursive
        models. They show the training error. Use a backtest for accuracy.

        Args:
            horizon: Last lead to return, or a list of leads.
            levels: Coverage of Gaussian bands by series and lead, such as
                [0.9]. Each level gets its own row.
        """
        if self._fitted is None:
            raise ValueError("Use fitted=True to retain fitted values")
        rows = self._fitted["unique_id"].isin(self._ids)
        return _polars_bands.in_pandas(self._fitted[rows], horizon, levels)

    @property
    def origin(self) -> pd.Timestamp:
        """Returns the first period after the latest observations."""
        return self._origin

    @property
    def training_rows(self) -> tuple[int, ...]:
        """Returns the number of resolved examples for each fitted estimator."""
        return self._counts

    @property
    def categories(self) -> dict[str, tuple[str | int, ...]]:
        """Returns the fitted static labels in their one-hot column order."""
        return dict(self._schema.vocabulary)

    def _grid(
        self, horizon: int | None
    ) -> tuple[abc.Sequence[int], pd.DatetimeIndex]:
        """Selects fitted leads up to the requested forecast horizon."""
        steps = (
            self._leads[-1]
            if horizon is None
            else _validation.positive(horizon, "horizon")
        )
        if self._model.strategy == "recursive":
            if self._schema.past and steps > 1:
                raise ValueError(
                    "Use direct or stacked for multistep past features"
                )
            leads = range(1, steps + 1)
        else:
            if steps > self._leads[-1]:
                raise ValueError(
                    "Requested horizon exceeds fitted direct leads"
                )
            if steps < self._leads[0]:
                raise ValueError("No fitted leads within requested horizon")
            leads = tuple(lead for lead in self._leads if lead <= steps)
        dates = _calendar(self.origin, steps, self._schema.freq)
        if len(leads) < steps:
            dates = dates.take(np.asarray(leads) - 1)
        return leads, dates

    def _keys(self, dates: pd.DatetimeIndex) -> pd.DataFrame:
        return pd.MultiIndex.from_product(
            (self._ids, dates), names=_KEYS
        ).to_frame(index=False)

    def subset(self, ids: abc.Sequence[str | int]) -> "FittedRegression":
        """Selects series for prediction and updates without fitting again.

        Args:
            ids: Distinct active series IDs. Supply strings or integers.

        Returns:
            A forecaster with independent lag state in sorted ID order.
            Its future and update tables cover only the selected series.

        Raises:
            TypeError: For a scalar or other non-sequence.
            ValueError: For empty, duplicate, invalid or unknown IDs.
        """
        rows = _transfer.positions(self._ids, ids)
        return dataclasses.replace(
            self,
            _ids=tuple(self._ids[i] for i in rows),
            _context=_transfer.select(self._context, rows),
            _reference=self._reference[rows],
            _reserved=self._reserved.union(self._ids),
        )

    def transfer(self, history: DataSource) -> "FittedRegression":
        """Forecasts new series from their observed history with fixed weights.

        Args:
            history: Contiguous observations for new IDs at the fitted
                frequency. Include the original features and release times.
                Series must end together and cover the model's lag windows.

        Returns:
            An independent forecaster using the fitted estimators and
            category vocabulary. Each new history initializes its own lags
            and, if enabled, target scaling.

        Raises:
            ValueError: For reused IDs, invalid history, unknown categories
                or a forecast origin earlier than this forecaster's origin.
        """
        return self._transfer_frame(self._schema.history(history))

    def replace_history(self, history: DataSource) -> "FittedRegression":
        """Return a new forecast state rebuilt from corrected observations.

        Include all current IDs, their static and dynamic fields and enough
        released history to compute every lag. Expanding and exponential
        features restart from the supplied first observation. Forecasts
        cannot move backwards. Weights and target scales stay fixed.
        """
        return self._replace_frame(self._schema.history(history))

    def _replace_frame(self, frame: pd.DataFrame) -> "FittedRegression":
        """Rebuild lag state from validated, possibly transformed history."""
        context, origin, reference = _transfer.rebuild(
            frame,
            self._schema,
            self._model,
            self._ids,
            self.origin,
            self._context,
        )
        return dataclasses.replace(
            self,
            _context=_retained.limit(context, self.retained_history),
            _origin=origin,
            _reference=reference,
            _fitted=None,
        )

    def _transfer_frame(self, frame: pd.DataFrame) -> "FittedRegression":
        """Transfers to validated and optionally transformed observations."""
        reserved = self._reserved.union(self._ids)
        schema = input_scales.covering(self._schema, frame)
        ids, context, origin, reference = _transfer.prepare(
            frame, schema, self._model, self.origin, reserved
        )
        return dataclasses.replace(
            self,
            _schema=schema,
            _ids=ids,
            _context=_retained.limit(context, self.retained_history),
            _origin=origin,
            _reference=reference,
            _reserved=reserved,
            _fitted=None,
        )

    def make_future_dataframe(self, horizon: int | None = None) -> pd.DataFrame:
        """Returns a template with the exact IDs and dates needed by predict."""
        _, dates = self._grid(horizon)
        return self._keys(dates)

    def get_missing_future(
        self, future: DataSource, horizon: int | None = None
    ) -> pd.DataFrame:
        """Returns the forecast keys missing from a partial future table."""
        return self._schema.keys(future, self.make_future_dataframe(horizon))

    def predict(
        self,
        horizon: int | None = None,
        *,
        future: DataSource | None = None,
        before_predict: hooks.Before | None = None,
        after_predict: hooks.After | None = None,
    ) -> pd.DataFrame:
        """Forecasts from the last observation without changing fitted state.

        Args:
            horizon: Last period to include, defaulting to the fitted horizon.
                For sparse fits, returns only selected leads up to this limit.
            future: Target-date values of known features, keyed by unique_id
                and ds, with known_at strictly before the forecast origin.
            before_predict: Receives the regressor inputs in a DataFrame.
                Return finite features with the same index and columns.
            after_predict: Receives predictions in original units as a Series.
                Return a finite Series with the same index. Changes feed
                subsequent recursive steps. Each hook runs once per lead
                or once for the entire batch for stacked models.

        Returns:
            One row per ID and lead with the point prediction, origin and
            last observed target for direction comparisons.

        Raises:
            ValueError: For invalid leads, covariates or predictions.
        """
        leads, dates = self._grid(horizon)
        result = self._keys(dates)
        inputs = result
        if future is not None or self._schema.known_by_horizon:
            inputs = self._schema.future(
                result if future is None else future, result, self.origin, leads
            )
        elif self._schema.known:
            raise _row_errors.absent(input_scales.supplied(self._schema).known)
        return self._predict_frame(
            inputs, leads, dates, before_predict, after_predict
        )

    def _predict_frame(
        self,
        inputs: pd.DataFrame,
        leads: abc.Sequence[int],
        dates: pd.DatetimeIndex,
        before_predict: hooks.Before | None = None,
        after_predict: hooks.After | None = None,
    ) -> pd.DataFrame:
        """Consumes a future grid checked by the fitted schema or a panel."""
        result = inputs[_KEYS].reset_index(drop=True).copy()
        known = design.future_features(
            inputs, self._schema, self._model.calendar, dates
        )
        result["origin"] = self.origin
        result["horizon"] = np.tile(
            np.asarray(leads, dtype=np.int64), len(self._ids)
        )
        context = self._context
        callbacks = hooks.Hooks(
            before_predict,
            after_predict,
            result,
            self.feature_names,
            context,
            len(leads),
        )
        with np.errstate(over="ignore", invalid="ignore"):
            values = self._predict(known, leads, callbacks)
            values = values * context.scale + context.center
        with errors.checking("predict"):
            if not np.isfinite(values).all():
                raise ValueError("Rescaled predictions must be finite")
        result["reference"] = np.repeat(self._reference, len(dates))
        result["prediction"] = (
            callbacks.output if after_predict is not None else values.ravel()
        )
        return result

    def _predict(
        self,
        known: np.ndarray,
        leads: abc.Sequence[int],
        callbacks: hooks.Hooks,
    ) -> np.ndarray:
        """Advances recursive features only on a private copy of the tail."""
        state = self._context
        if self._model.strategy == "stacked":
            last = np.column_stack((state.last, state.extra))
            return _stacked_prediction(
                callbacks.wrap(self._estimators[0]), last, known, leads
            )
        size, steps, _ = known.shape
        width = self._model.spec.width
        keep = self.retained_history
        tail = np.empty((size, keep + steps))
        tail[:, :keep] = state.tail
        last, running = state.last, state.running
        direct = self._model.strategy == "direct"
        for step in range(steps):
            end = keep + step
            if step and not direct:
                # The first step uses cached features. From the second
                # step on, at least one new prediction extends the tail.
                last, running = pooled_features.step(
                    self._model.spec,
                    tail[:, end - width : end],
                    last,
                    running,
                )
            model = self._estimators[step if direct else 0]
            history = np.column_stack((last, state.extra))
            tail[:, end] = _predict(
                callbacks.wrap(model, step), history, known[:, step]
            )
        return tail[:, keep:]

    def update(self, new_data: DataSource) -> "FittedRegression":
        """Updates observed lags and past features without refitting weights.

        Args:
            new_data: Contiguous observations for every fitted ID, starting
                at origin. Include the same features used during fitting.

        Returns:
            This forecaster at the next origin. If validation fails, neither
            the feature state nor the origin changes.

        Raises:
            ValueError: For changed static values or an invalid update grid.
        """
        return self._advance(self._schema.history(new_data))

    def _advance(self, frame: pd.DataFrame) -> "FittedRegression":
        """Consumes released observations checked by the schema or a panel."""
        size = len(self._ids)
        steps = len(frame) // size
        dates = _calendar(self.origin, steps + 1, self._schema.freq)
        expected = pd.MultiIndex.from_product(
            (self._ids, dates[:-1]), names=_KEYS
        )
        if not pd.MultiIndex.from_frame(frame[_KEYS]).equals(expected):
            raise _update_errors.mismatch(frame, self._ids, self.origin)
        state = self._context
        targets = frame["y"].to_numpy().reshape(size, steps)
        final = frame.iloc[steps - 1 :: steps]
        past = final[list(self._schema.past)].to_numpy(dtype=float)
        extra = np.column_stack((past, self._schema.fixed(final)))
        start = len(self._schema.past)
        if not np.array_equal(extra[:, start:], state.extra[:, start:]):
            raise ValueError("Static features cannot change during updates")
        with np.errstate(over="ignore", invalid="ignore"):
            values = (targets - state.center) / state.scale
        if not np.isfinite(values).all():
            raise ValueError("Expected finite standardized observations")
        tail = np.column_stack((state.tail, values))
        last, running = state.last, state.running
        width = self._model.spec.width
        for index in range(1, steps + 1):
            end = self.retained_history + index
            recent = tail[:, end - width : end]
            last, running = pooled_features.step(
                self._model.spec, recent, last, running
            )
        self._context = dataclasses.replace(
            state,
            tail=tail[:, -self.retained_history :].copy(),
            last=last,
            running=running,
            extra=extra.copy(),
        )
        self._origin = dates[-1]
        self._reference = targets[:, -1].copy()
        return self
