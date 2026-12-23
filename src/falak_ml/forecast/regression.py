# SPDX-License-Identifier: SUL-1.0
"""Trains global scikit-learn regressors on time-ordered panel data."""

from collections import abc
import dataclasses
import functools
from typing import Any

import numpy as np
import pandas as pd
from sklearn import linear_model, pipeline, preprocessing

from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _forest_steps
from falak_ml.forecast import _global_design
from falak_ml.forecast import _input_scales as input_scales
from falak_ml.forecast import _model_output
from falak_ml.forecast import _observed, _pooled
from falak_ml.forecast import _ragged, _types
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast import _regression_releases
from falak_ml.forecast import _regressors
from falak_ml.forecast import _sample_weights
from falak_ml.forecast import pooled_features
from falak_ml.forecast.training_budget import TrainingBudget

_Array = features.Array


def _predict(model: Any, origins: _Array, known: _Array) -> _Array:
    """Combines the two feature groups for one lead."""
    return _checked(model, np.column_stack((origins, known)))


def _stacked_prediction(
    model: Any, origins: _Array, known: _Array, leads: abc.Sequence[int]
) -> _Array:
    """Forecasts each ID and lead from a single fixed origin in one batch."""
    size, steps, features_count = known.shape
    width = origins.shape[1]
    design = np.empty((size, steps, width + features_count + 1))
    design[:, :, :width] = origins[:, None]
    design[:, :, width:-1] = known
    design[:, :, -1] = leads
    result = _checked(model, design.reshape(size * steps, -1))
    return result.reshape(size, steps)


def _checked(model: Any, design: _Array) -> _Array:
    """Checks for invalid predictions before feeding back into history."""
    values = errors.call("predict", _forest_steps.predict, model, design)
    rule = "Regressor must predict one finite value per ID, but"
    rule = f"{rule} {type(model).__name__}"
    with errors.checking("predict"):
        predictions = _model_output.numbers(rule, values, len(design))
    return predictions.astype(float, copy=False)


def _cutoffs(dates: np.ndarray, future: pd.DataFrame) -> np.ndarray:
    """Reproduces the current delay at each historical training origin."""
    origin = future.attrs.get("forecast_origin")
    if origin is not None:
        # Reproduce the outer delay at each training origin. With a two-day
        # bridge, Tuesday's lag features must be available before Friday.
        bridge = np.unique(future.loc[future["ds"] < origin, "ds"])
        if bridge.size:
            dates = np.concatenate((dates, bridge))[bridge.size :]
    return dates


def _training(
    history: pd.DataFrame,
    future: pd.DataFrame,
    values: _Array,
    origins: _Array,
    known: _Array,
    *,
    use_known: bool = True,
) -> _pooled.Training:
    """Aligns publication times with the sorted ID-by-date feature grid."""
    releases, known_at = _regression_releases.checked(
        history,
        future,
        # Lookup keys still select observations when removed from the design.
        use_known=use_known and len(future.columns) > 2,
    )
    if releases is None and known_at is None:
        return _pooled.Training(values, origins, known)
    times = history[["unique_id", "ds"]].reset_index(drop=True)
    if releases is not None:
        times["available_at"] = releases
    if known_at is not None:
        times["known_at"] = known_at
    times = times.sort_values(["unique_id", "ds"])
    if releases is not None:
        # A single delayed label holds back its entire series prefix.
        stamps = times["available_at"].to_numpy().reshape(values.shape)
        releases = np.maximum.accumulate(stamps, axis=1)
    if known_at is not None:
        known_at = times["known_at"].to_numpy().reshape(values.shape)
    count = values.shape[1]
    dates = times["ds"].to_numpy()[:count]
    return _pooled.Training(
        values,
        origins,
        known,
        dates=dates,
        cutoffs=_cutoffs(dates, future),
        releases=releases,
        known_at=known_at,
    )


def _aligned_inputs(
    history: pd.DataFrame,
    future: pd.DataFrame,
    values: _Array,
    origins: _Array,
    known: _Array,
) -> tuple[_pooled.Training, _Array]:
    """Aligns observed features with the latest published lag at each origin."""
    size, count = values.shape
    training = _training(history, future, values, origins, known[:, :count])
    inputs = known[:, count:]
    frame, schema = _observed.attach(history)
    if schema is None:
        return training, inputs
    frame = frame.sort_values(["unique_id", "ds"])
    raw = frame[list(schema.past)].to_numpy(dtype=float)
    past = raw.reshape(size, count, len(schema.past))[:, -origins.shape[1] :]
    fixed = frame.iloc[::count].copy()
    for name, levels in schema.vocabulary:
        fixed[name] = _ragged.coded(fixed[name], levels)
    static = schema.fixed(fixed)
    group = dataclasses.replace(training, past=past, static=static)
    # Hold the last publication fixed through the bridge and future steps.
    held = np.column_stack((past[:, -1], static))
    observed = np.broadcast_to(
        held[:, None], (*inputs.shape[:2], held.shape[1])
    )
    return group, np.concatenate((observed, inputs), axis=2)


@dataclasses.dataclass(frozen=True)
class _Window:
    """Combines pooled training blocks with a common prediction grid."""

    groups: list[_pooled.Training]
    last: _Array
    inputs: _Array
    tail: _Array
    running: _Array
    center: _Array
    scale: _Array
    floor: _Array
    keys: pd.DataFrame


def _unequal(model, history, future, freq) -> _Window:
    """Retains every released row of a checked panel, series by series."""
    frame, schema = _observed.attach(history.copy())
    if schema is None:
        known = tuple(sorted(set(future) - {"unique_id", "ds"}))
        schema = _ragged.Schema(freq, known, (), (), ())
    frame, schema = input_scales.prepare(model, frame, schema)
    future = input_scales.extend(schema, future)
    for name, levels in schema.vocabulary:
        frame[name] = _ragged.coded(frame[name], levels)
    releases, known_at = _regression_releases.checked(
        history, future, use_known=bool(schema.known)
    )
    if releases is not None:
        frame["available_at"] = releases
    if known_at is not None:
        frame["known_at"] = known_at
    weights = dict(sample_weight=_sample_weights.attach(frame, history))
    blocks = list(_global_design.blocks(frame, schema, model, **weights))
    return _window(model, blocks, schema, future)


def _window(model, blocks, schema, future) -> _Window:
    """Aligns a prepared series design with the upcoming forecast dates."""
    groups = [
        (
            block.training
            if block.training.cutoffs is not None
            else dataclasses.replace(
                block.training, cutoffs=_cutoffs(block.training.dates, future)
            )
        )
        for block in blocks
    ]
    context = _global_design.context(blocks, model.spec)
    dates = pd.DatetimeIndex(future["ds"].unique())
    known = _global_design.future_features(
        future, schema, model.calendar, dates
    )
    observed = np.broadcast_to(
        context.extra[:, None], (*known.shape[:2], context.extra.shape[1])
    )
    inputs = np.concatenate((observed, known), axis=2)
    return _Window(
        groups,
        context.last,
        inputs,
        context.tail,
        context.running,
        context.center,
        context.scale,
        _global_design.floors(blocks),
        future[["unique_id", "ds"]].copy(),
    )


@dataclasses.dataclass(frozen=True)
class _Regression(_types.ForecasterBase):
    """Fits one pooled forecasting model per training fold or lead time."""

    estimator: Any
    spec: features.Features | pooled_features.Features
    strategy: str
    calendar: bool
    scale: bool
    scale_inputs: input_scales.Option = None
    training_budget: TrainingBudget | None = None

    @property
    def change_step(self) -> int:
        """Returns the steps that a learned change covers, or 0 for levels."""
        return getattr(self.estimator, "change_step", 0)

    def prepare(
        self, history: pd.DataFrame, future: pd.DataFrame, freq: str
    ) -> _Window:
        """Shares the same release-aware design across distribution models."""
        if self.scale_inputs or history.attrs.get("forecast_unequal_starts"):
            return _unequal(self, history, future, freq)
        panel = features.make_panel(history, future, freq, self.calendar)
        values = panel.targets
        leads = 1 if self.strategy == "recursive" else panel.horizon
        required = self.spec.width + leads
        if values.shape[1] < required:
            raise ValueError(f"Need at least {required} observations per ID.")
        if self.scale:
            values, center, divisor = _pooled.standardize(
                values, self.change_step
            )
        else:
            center = np.zeros((len(values), 1))
            divisor = np.ones((len(values), 1))
        origins = self.spec.history(values)
        group, inputs = _aligned_inputs(
            history, future, values, origins, panel.known
        )
        weights = _sample_weights.grid(history, values.shape)
        group = dataclasses.replace(
            group, weights=weights, same_units=self.spec.same_units
        )
        return _Window(
            [group],
            origins[:, -1],
            inputs,
            values[:, -self.spec.width :],
            pooled_features.initialize(self.spec, values),
            center,
            divisor,
            _pooled.floor(panel.targets, center, divisor),
            panel.keys,
        )

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Trains on history and forecasts the next contiguous future dates."""
        panel = self.prepare(history, future, freq)
        predictions = self._forecast(panel)
        if self.scale:
            with np.errstate(over="ignore", invalid="ignore"):
                predictions = predictions * panel.scale + panel.center
        with errors.checking("predict"):
            if not np.isfinite(predictions).all():
                raise ValueError("Rescaled predictions must be finite.")
        return panel.keys.assign(prediction=predictions.ravel()).sort_index()

    def _forecast(self, panel: _Window) -> _Array:
        """Aligns past features with labels and known inputs at each lead."""
        last, inputs = panel.last, panel.inputs
        limit = dict(budget=self.training_budget)
        train = functools.partial(
            _pooled.train, panel.groups, self.estimator, **limit
        )
        size, horizon, _ = inputs.shape
        predictions = np.empty((size, horizon))
        if self.strategy == "stacked":
            leads = range(1, horizon + 1)
            model, _ = train(leads, stacked=True)
            return _stacked_prediction(model, last, inputs, leads)
        if self.strategy == "direct":
            for step in range(horizon):
                model, _ = train((step + 1,))
                predictions[:, step] = _predict(model, last, inputs[:, step])
            return predictions

        width = self.spec.width
        model, _ = train((1,))
        # Retain only the tail required to advance the recursive features.
        tail = np.empty((size, width + horizon))
        tail[:, :width] = panel.tail
        running = panel.running
        for step in range(horizon):
            if step:
                last, running = pooled_features.step(
                    self.spec, tail[:, step : step + width], last, running
                )
            predictions[:, step] = _predict(model, last, inputs[:, step])
            tail[:, width + step] = predictions[:, step]
        return predictions


def regression(
    estimator: Any = None,
    *,
    lags: abc.Sequence[int] = (1, 2, 7),
    windows: abc.Sequence[int] = (7,),
    ewm: abc.Sequence[float] = (0.3,),
    strategy: str = "recursive",
    calendar: bool = True,
    scale: bool = True,
    transforms: abc.Mapping[int, features.Transform] | None = None,
    scale_inputs: bool | abc.Sequence[str] | None = None,
    training_budget: TrainingBudget | None = None,
) -> _Regression:
    """Makes a global regression forecaster for one or many aligned series.

    When the runner supplies publication times, each training example needs
    its target-date covariates and complete target history strictly before
    its own origin, using the same delay bridge as the current forecast.
    Past observations follow the same releases as targets and stay fixed
    through prediction. Static labels are one-hot encoded within each fold.
    Calling the model on plain frames assumes timely inputs.

    Args:
        estimator: Cloneable scikit-learn regressor. Defaults to Ridge on
            standardized features. A fresh clone is fitted at each origin
            and for each lead when using direct forecasts.
        lags: One-based offsets from the first unknown target at each origin.
        windows: Window lengths for trailing mean and population deviation.
        ewm: Exponential smoothing weights in (0, 1], seeded with the first y.
        strategy: "recursive" feeds forecasts into a one-step model. "direct"
            trains a separate model for each lead from a fixed origin.
            "stacked" shares one model across leads, adding the lead number
            to each fixed-origin example.
        calendar: Include cyclical hour, weekday and year plus a weekend flag.
        scale: Standardize targets separately by ID using the training history.
            Lag and rolling features use the same standardized units.
        transforms: Maps window lengths to functions. Each receives a copy of
            the trailing values, shape (series, length), oldest first, and
            returns one finite value per series, shape (series,).
        scale_inputs: Add a copy of each known or past input measured from
            its series' usual level, or name the inputs. By default only
            predictors do this. See docs/input-levels.md.
        training_budget: Most series or rows to learn from, as a
            TrainingBudget. Uses every row by default.

    Returns:
        A callable accepting history and future DataFrames and keyword freq.
        Both frames require unique_id, ds and any numeric covariates known at
        forecast time. Only history includes y. Forecasts contain unique_id,
        ds and prediction in the order of the supplied future rows.

    Raises:
        ValueError: If feature options, strategy or estimator are invalid.
        TypeError: If a transform or boolean option has the wrong type.
    """
    if strategy not in ("recursive", "direct", "stacked"):
        raise ValueError("strategy must be 'recursive', 'direct' or 'stacked'.")
    if not isinstance(scale, bool) or not isinstance(calendar, bool):
        raise TypeError("scale and calendar must be booleans.")
    if transforms is not None and not isinstance(transforms, abc.Mapping):
        raise TypeError("transforms must map lengths to functions.")
    if not isinstance(training_budget, (TrainingBudget, type(None))):
        raise TypeError("training_budget must be a TrainingBudget")
    spec = features.recipe(lags, windows, ewm, transforms)
    if estimator is None:
        estimator = pipeline.make_pipeline(
            preprocessing.StandardScaler(), linear_model.Ridge()
        )
    _regressors.check(estimator)
    return _Regression(
        estimator,
        spec,
        strategy,
        calendar,
        scale,
        input_scales.option(scale_inputs),
        training_budget,
    )
