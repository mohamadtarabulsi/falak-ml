# SPDX-License-Identifier: SUL-1.0
"""Fits reusable global regressors for series with different start dates."""

from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _global_design as design
from falak_ml.forecast import _horizon_features as horizon_features
from falak_ml.forecast import _input_scales as input_scales
from falak_ml.forecast import _pooled
from falak_ml.forecast import _prepared_fit
from falak_ml.forecast import _ragged
from falak_ml.forecast import _recursive_fitted
from falak_ml.forecast import _retained
from falak_ml.forecast import _sample_weights
from falak_ml.forecast import _transformed_regression as transformed
from falak_ml.forecast import _validation
from falak_ml.forecast import learner_input
from falak_ml.forecast._prepared_fit import (
    training_leads as _training_leads,
)
from falak_ml.forecast._fitted_model import FittedRegression
from falak_ml.forecast.panel import _calendar
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.regression import _Regression, regression
from falak_ml.forecast.training_budget import TrainingBudget
from falak_ml.forecast.transforms import _Transform


@dataclasses.dataclass(frozen=True)
class PreparedRegression:
    """Keeps a training fold's lag features and scaling for repeated fits."""

    _model: _Regression
    _schema: _ragged.Schema
    _ids: tuple[str, ...]
    _leads: abc.Sequence[int]
    _groups: list[design.Block]
    _origin: pd.Timestamp
    _reference: np.ndarray
    _transformation: transformed.Applied | None = None
    _budget: TrainingBudget | None = None

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Returns ordered estimator inputs, including any stacked lead."""
        return design.feature_names(self._model, self._schema)

    def _batches(self) -> abc.Iterator[_pooled.Batch]:
        """Builds one fresh matrix at a time for estimators that mutate X."""
        training = [group.training for group in self._groups]
        if self._model.strategy == "stacked":
            yield _pooled.batch(
                training, self._leads, stacked=True, budget=self._budget
            )
        elif self._model.strategy == "direct":
            for lead in self._leads:
                yield _pooled.batch(training, (lead,), budget=self._budget)
        else:
            yield _pooled.batch(training, (1,), budget=self._budget)

    def iter_xy(self, *, as_numpy: bool = False) -> learner_input.Inputs:
        """Yield (lead, X, y, weights) per estimator, lead None for stacks."""
        return learner_input.pandas_batches(
            self._batches(),
            self.feature_names,
            self._model.strategy,
            self._leads,
            as_numpy,
        )

    def frame_regressor(self, estimator: Any) -> Any:
        """Wrap a regressor to fit and predict with named pandas inputs."""
        return learner_input.named(estimator, self.feature_names)

    def to_frame(self) -> pd.DataFrame:
        """Returns eligible training rows in estimator order.

        Actual is in observed units. Target holds the potentially scaled
        response used for training. Only feature_names are model inputs.
        """
        return _prepared_fit.to_frame(self)

    def fitted_values(
        self,
        model: FittedRegression | transformed.TransformedRegression,
        *,
        steps: int = 1,
    ) -> pd.DataFrame:
        """Replay training rows on demand, even with trimmed model history."""
        # pylint: disable=protected-access
        count = _validation.positive(steps, "steps")
        if count > 1:
            _recursive_fitted.steps(
                count, self._model.strategy, self._schema.past
            )
        wrapped = isinstance(model, transformed.TransformedRegression)
        inner = model._inner if wrapped else model
        if (
            not isinstance(inner, FittedRegression)
            or inner._schema is not self._schema
            or wrapped != (self._transformation is not None)
            or inner._ids != self._ids
            or inner.origin != self._origin
        ):
            raise ValueError("Expected a model fitted on this preparation")
        state = _prepared_fit.Training(inner._model, {})
        for batch, learner in zip(
            self._batches(), inner._estimators, strict=True
        ):
            state.learners.append(learner)
            state.record(batch, self._groups, self._ids, count, False)
        rows = pd.concat(state.rows, ignore_index=True)
        if self._transformation is not None:
            rows = model._restrict(self._transformation._fitted(rows))
        return rows.reset_index(drop=True)

    def fit(
        self,
        estimator: Any = None,
        *,
        fitted: bool | int = False,
        keep_last_n: int | None = None,
    ) -> FittedRegression | transformed.TransformedRegression:
        """Return a fitted clone of this recipe or a replacement estimator.

        Set fitted=True to keep original-scale predictions or pass a positive
        integer to replay that many recursive leads per origin. keep_last_n
        caps retained history and fitted dates per ID after training. It must
        cover the feature window minus one step, with at least one observation.
        """
        if estimator is None:
            estimator = self._model.estimator
        return self.fit_models(
            {"model": estimator}, fitted=fitted, keep_last_n=keep_last_n
        )["model"]

    def fit_models(
        self,
        models: abc.Mapping[str, Any],
        *,
        fit_kwargs: abc.Mapping[str, abc.Mapping[str, Any]] | None = None,
        fitted: bool | int = False,
        keep_last_n: int | None = None,
    ) -> dict[str, FittedRegression | transformed.TransformedRegression]:
        """Fit named regressors on a single pass over the prepared designs.

        Args:
            models: Nonempty mapping of names to scikit-learn regressors.
            fit_kwargs: Per-name scalar options for each learner's fit call.
                Supply weights in preprocess_regression for row alignment.
            fitted: Retain diagnostics as in fit.
            keep_last_n: Cap retained history and diagnostics as in fit.

        Returns:
            Independently usable fitted forecasters in request order.
        """
        keep = _retained.count(keep_last_n, self._model.spec.width)
        steps = _recursive_fitted.steps(
            fitted, self._model.strategy, self._schema.past
        )
        states = _prepared_fit.train(
            self._model,
            models,
            fit_kwargs,
            self._batches(),
            self._groups,
            self._ids,
            steps,
        )
        return {
            name: self._finish(state, keep) for name, state in states.items()
        }

    def _finish(
        self, state: _prepared_fit.Training, keep: int | None
    ) -> FittedRegression | transformed.TransformedRegression:
        """Create independent forecasting state and invert diagnostics."""
        model = state.model
        result = FittedRegression(
            model,
            self._schema,
            self._ids,
            self._leads,
            tuple(state.learners),
            tuple(state.counts),
            _retained.limit(design.context(self._groups, model.spec), keep),
            self._origin,
            self._reference.copy(),
            _fitted=(
                pd.concat(state.rows, ignore_index=True) if state.rows else None
            ),
        )
        # Differencing needs the entire replay path to restore target levels.
        fitted_model = (
            result
            if self._transformation is None
            else self._transformation.wrap(result)
        )
        # pylint: disable-next=protected-access
        result._fitted = _retained.diagnostics(result._fitted, keep)
        return fitted_model


def preprocess_regression(
    data: DataSource,
    model: _Regression | _Transform | None = None,
    *,
    horizon: int | abc.Sequence[int] = 1,
    output_chunk_shift: int = 0,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    known_by_horizon: horizon_features.Selection | None = None,
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    sample_weight: str | None = None,
    training_budget: TrainingBudget | None = None,
) -> PreparedRegression:
    """Pools all eligible windows from series that end on the same date.

    Args:
        data: Long-form observations with ds, y and optional unique_id.
            Each ID must have a contiguous history on the supplied frequency.
            Labels with available_at must be released before the next origin.
        model: A regression or lag_regression specification, optionally
            wrapped in transform(). Defaults to scaled ridge.
        horizon: Default prediction length. For direct and stacked forecasts,
            supply increasing leads such as [1, 7] to return selected dates.
            Differencing also fits all intermediate leads for inversion.
        output_chunk_shift: For direct or stacked with an integer horizon,
            skip this many periods after history. A shift of two starts at
            lead 3. Use absolute leads in known_by_horizon and predict.
        freq: A single pandas frequency for the entire group.
        known: Target-date numeric features available before the forecast
            origin. Supply known_at and the corresponding future values.
        known_by_horizon: Optional mapping from fitted direct or stacked leads
            to subsets of known. Use [] to exclude all at one lead. Omitted
            leads use all known columns.
        static: Numeric attributes that remain constant within each series.
        categorical: Static string or integer labels to encode as one-hot
            columns using the training vocabulary.
        past: Numeric observations available alongside y. Uses only the most
            recent row at each origin. Use direct or stacked for multiple leads.
        training_budget: Optional caps on training series and rows per
            estimator. Prediction still includes all series.
        sample_weight: Name of a nonnegative training weight column released
            with y. Assigns each example its target date's weight. Each fitted
            lead needs at least one positively weighted training example.

    Returns:
        A reusable set of training features, labels and origin masks.

    Raises:
        ValueError: For invalid history, options or insufficient observations.
        TypeError: For an invalid model or feature name sequence.
    """
    if model is None:
        model = regression()
    recipe = model if isinstance(model, _Transform) else None
    if recipe is not None:
        model = recipe.model
    if not isinstance(model, _Regression):
        raise TypeError("Expected a forecast.regression model")
    leads = _training_leads(horizon, model.strategy, output_chunk_shift)
    source = read_data(data)
    selected = ()
    if recipe is not None and recipe.lags != () and len(leads) != leads[-1]:
        # Invert differences along complete paths before selecting dates.
        if leads[-1] > len(source):
            raise ValueError("Insufficient history to fit intermediate leads")
        selected = tuple(leads)
        leads = range(1, leads[-1] + 1)
    columns = _ragged.names(known)
    schema = _ragged.Schema(
        freq,
        columns,
        _ragged.names(static),
        _ragged.names(past),
        _ragged.vocabulary(source, categorical),
        horizon_features.normalize(
            known_by_horizon, columns, leads, model.strategy
        ),
    )
    if schema.past and model.strategy == "recursive" and leads[-1] > 1:
        raise ValueError("Use direct or stacked for multistep past features")
    frame = schema.history(source)
    applied = None
    if recipe is not None:
        frame, applied = transformed.prepare(frame, recipe, leads)
        applied = dataclasses.replace(applied, selected=selected)
    frame = _sample_weights.align(
        source,
        frame,
        sample_weight,
        features=schema.known
        + schema.static
        + schema.past
        + tuple(name for name, _ in schema.vocabulary),
    )
    frame, schema = input_scales.prepare(model, frame, schema)
    edges = design.boundaries(frame)
    groups = list(
        design.blocks(
            frame, schema, model, sample_weight=sample_weight, edges=edges
        )
    )
    return PreparedRegression(
        model,
        schema,
        tuple(frame["unique_id"].to_numpy()[edges[:-1]]),
        leads,
        groups,
        _calendar(frame["ds"].max(), 2, freq)[-1],
        frame["y"].to_numpy()[edges[1:] - 1],
        applied,
        training_budget or model.training_budget,
    )


def fit_regression(
    data: DataSource,
    model: _Regression | _Transform | None = None,
    *,
    horizon: int | abc.Sequence[int] = 1,
    output_chunk_shift: int = 0,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    known_by_horizon: horizon_features.Selection | None = None,
    static: abc.Sequence[str] = (),
    categorical: abc.Sequence[str] = (),
    past: abc.Sequence[str] = (),
    sample_weight: str | None = None,
    training_budget: TrainingBudget | None = None,
    fitted: bool | int = False,
    keep_last_n: int | None = None,
) -> FittedRegression | transformed.TransformedRegression:
    """Pools all eligible windows from series that end on the same date.

    Args:
        data: Long-form observations with ds, y and optional unique_id.
            Each ID must have a contiguous history on the supplied frequency.
            Labels with available_at must be released before the next origin.
        model: A regression or lag_regression specification, optionally
            wrapped in transform(). Defaults to scaled ridge.
        horizon: Default prediction length. For direct and stacked forecasts,
            supply increasing leads such as [1, 7] to return selected dates.
            Differencing also fits all intermediate leads for inversion.
        output_chunk_shift: For direct or stacked with an integer horizon,
            skip this many periods after history. A shift of two starts at
            lead 3. Use absolute leads in known_by_horizon and predict.
        freq: A single pandas frequency for the entire group.
        known: Target-date numeric features available before the forecast
            origin. Supply known_at and the corresponding future values.
        known_by_horizon: Optional mapping from fitted direct or stacked leads
            to subsets of known. Use [] to exclude all at one lead. Omitted
            leads use all known columns.
        static: Numeric attributes that remain constant within each series.
        categorical: Static string or integer labels to encode as one-hot
            columns using the training vocabulary.
        past: Numeric observations available alongside y. Uses only the most
            recent row at each origin. Use direct or stacked for multiple leads.
        training_budget: Optional caps on training series and rows per
            estimator. Prediction still includes all series.
        sample_weight: Name of a nonnegative training weight column released
            with y. Assigns each example its target date's weight. Each fitted
            lead needs at least one positively weighted training example.
        fitted: Keep in-sample predictions for fitted_values(). A positive
            integer replays that many recursive leads from each origin.
        keep_last_n: Cap retained observations and fitted target dates
            per series after training. Must cover the feature window
            minus one step, with a minimum of one observation.

    Returns:
        A fitted global regressor that can forecast repeatedly and accept
        new observed values without training again.

    Raises:
        ValueError: For invalid history, options or insufficient observations.
        TypeError: For an invalid model or feature name sequence.
    """
    prepared = preprocess_regression(
        data,
        model,
        horizon=horizon,
        output_chunk_shift=output_chunk_shift,
        freq=freq,
        known=known,
        known_by_horizon=known_by_horizon,
        static=static,
        categorical=categorical,
        past=past,
        sample_weight=sample_weight,
        training_budget=training_budget,
    )
    return prepared.fit(fitted=fitted, keep_last_n=keep_last_n)
