# SPDX-License-Identifier: SUL-1.0
"""Apply predictor training inputs to each released quantile forecast window."""

from collections import abc
import dataclasses

import pandas as pd

from falak_ml.forecast import _count_forecasts
from falak_ml.forecast import _horizon_features as horizon_features
from falak_ml.forecast import _input_scales as input_scales
from falak_ml.forecast import _regression_window as window
from falak_ml.forecast._recursive_quantiles import Recursive
from falak_ml.forecast.count_regression import _Counts, _validate
from falak_ml.forecast.forest_distribution import _Forecast
from falak_ml.forecast.panel import _RESERVED
from falak_ml.forecast.probabilistic import _QuantileRegression
from falak_ml.forecast.regression import _Regression, _window
from falak_ml.forecast.regression_cv import (
    _Fold,
    _indexed_inputs,
    _Inputs,
)
from falak_ml.forecast.transforms import _Transform

_COUNTS = (_Counts, _count_forecasts.Recipe)


@dataclasses.dataclass(frozen=True)
class Calibrated:
    """A point forecast recipe and its trailing window of held-out errors."""

    model: abc.Callable
    windows: int


@dataclasses.dataclass(frozen=True)
class Training:
    """A replayable model with the predictor's immutable input choices."""

    recipe: abc.Callable | Calibrated
    sample_weight: str | None
    known_by_horizon: horizon_features.Plan

    def check(self, options: dict) -> None:
        """Rejects engines that would silently drop predictor inputs."""
        key = self.sample_weight
        roles = ("known", "past", "categorical", "static")
        if key is not None and (
            not isinstance(key, str)
            or not key.strip()
            or key in _RESERVED
            or key.endswith("_at")
            or any(key in options[role] for role in roles)
        ):
            raise ValueError("sample_weight requires a separate weight column")
        if key is None and not self.known_by_horizon:
            raise ValueError("Expected predictor training inputs")
        if isinstance(self.recipe, (_QuantileRegression, Recursive)):
            models = self.recipe.models
        elif isinstance(self.recipe, (_Forecast, *_COUNTS)):
            models = (self.recipe.model,)
        elif isinstance(self.recipe, Calibrated):
            model = self.recipe.model
            models = (model.model if isinstance(model, _Transform) else model,)
        else:
            models = ()
        if not models or any(not isinstance(m, _Regression) for m in models):
            raise ValueError(
                "sample_weight and known_by_horizon require a forest, a "
                "count or calibrated regression model, or a quantile "
                "regression with a strategy other than 'masked'"
            )
        for model in models:
            plan = horizon_features.normalize(
                dict(self.known_by_horizon),
                options["known"],
                options["horizon"],
                model.strategy,
            )
            if plan != self.known_by_horizon:
                raise ValueError("Invalid known_by_horizon selection")

    def bind(self, source: pd.DataFrame, name: str, options: dict):
        """Uses the regression backtest's as-of lookups on each origin."""
        self.check(options)
        inputs = _Inputs(
            _indexed_inputs(source.reset_index(drop=True)),
            options["known"],
            self.known_by_horizon,
            self.sample_weight,
            options["horizon"][-1],
        )
        roles = window.Roles(
            options["static"], options["past"], options["categorical"]
        )

        def bind_model(model):
            transform = model if isinstance(model, _Transform) else None
            return _Released(
                _Fold(
                    model=model.model if transform else model,
                    name=name,
                    interval=1,
                    fitted=False,
                    inputs=inputs,
                    recipe=transform,
                    roles=roles,
                    keep_last_n=None,
                    before_predict=None,
                    after_predict=None,
                    training_budget=None,
                )
            )

        if isinstance(self.recipe, Calibrated):
            recipe = dataclasses.replace(
                self.recipe, model=bind_model(self.recipe.model)
            )
        elif isinstance(self.recipe, (_Forecast, Recursive, *_COUNTS)):
            recipe = _ReleasedDistribution(self.recipe, inputs, roles)
        else:
            recipe = dataclasses.replace(
                self.recipe, models=tuple(map(bind_model, self.recipe.models))
            )
        # The fold selects released inputs itself. Asking the outer panel
        # for all known values would reject missing, excluded future cells.
        outer = dict(
            options,
            known=() if self.known_by_horizon else options["known"],
            static=(),
            past=(),
            categorical=(),
        )
        return recipe, outer


def by_lead(recipe, source, schema, sample_weight, horizon):
    """Trains a count recipe on the known inputs selected for each lead."""
    inputs = _Inputs(
        _indexed_inputs(source.reset_index(drop=True)),
        schema.known,
        schema.known_by_horizon,
        sample_weight,
        horizon,
    )
    return _ReleasedDistribution(recipe, inputs, window.Roles((), (), ()))


@dataclasses.dataclass(frozen=True)
class _Released:
    """Isolates in-place column attachment between quantile levels."""

    fold: _Fold

    def __call__(self, history, future, *, freq):
        return self.fold(history.copy(), future.copy(), freq=freq)


@dataclasses.dataclass(frozen=True)
class _ReleasedDistribution:
    """Uses the point regression fold's training and future input rules."""

    recipe: _Forecast | Recursive | _Counts | _count_forecasts.Recipe
    inputs: _Inputs
    roles: window.Roles

    def __call__(self, history, future, *, freq):
        if isinstance(self.recipe, _COUNTS):
            _validate(history)
        history, future = history.copy(), future.copy()
        steps = future["ds"].nunique()
        plan = self.inputs.future(future, steps)
        schema = self.roles.attach(
            history, self.inputs.source, freq, self.inputs.known, plan
        )
        prepared = window.prepare(
            self.recipe.model,
            None,
            self.inputs.training(history, future.attrs["forecast_origin"]),
            future,
            schema,
            self.inputs.leads(steps),
            self.inputs.sample_weight,
        )
        # pylint: disable-next=protected-access
        blocks, schema = prepared._groups, prepared._schema
        future = input_scales.extend(schema, future)
        panel = _window(self.recipe.model, blocks, schema, future)
        return self.recipe.predict(panel, future)
