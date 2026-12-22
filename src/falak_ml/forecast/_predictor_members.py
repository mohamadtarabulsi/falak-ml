# SPDX-License-Identifier: SUL-1.0
"""Fits one candidate on all history for live forecasts."""

import dataclasses

import pandas as pd

from falak_ml.forecast import _horizon_features as horizon_features
from falak_ml.forecast import _input_scales as input_scales
from falak_ml.forecast import _predictor_trained
from falak_ml.forecast import _ragged
from falak_ml.forecast import _recipe_inputs
from falak_ml.forecast import _refit_schedule
from falak_ml.forecast import _staggered_training as training_grids
from falak_ml.forecast import _zones
from falak_ml.forecast import fitted
from falak_ml.forecast._predictor_local import LocalMember, training_inputs
from falak_ml.forecast._predictor_neural import NeuralMember
from falak_ml.forecast.fitted import FittedRegression
from falak_ml.forecast.neural import _Neural
from falak_ml.forecast.regression import _Regression


def _pooled_fit(
    data: pd.DataFrame,
    model: _Regression,
    *,
    horizon: int,
    freq: str,
    known: tuple[str, ...],
    static: tuple[str, ...],
    categorical: tuple[str, ...],
    past: tuple[str, ...],
    sample_weight: str | None,
    known_by_horizon: horizon_features.Selection,
) -> FittedRegression:
    """Trains on every series and forecasts those that end last.

    A deployed model then learns from the same kinds of rows as the backtest
    fits that led to its selection.
    """
    frame, schema = _ragged.checked_history(
        data,
        freq,
        known,
        static,
        categorical,
        past,
        sample_weight=sample_weight,
    )
    plan = horizon_features.normalize(
        known_by_horizon, known, range(1, horizon + 1), model.strategy
    )
    origin = frame["origin"].max()
    history, fields = training_grids.prefix(
        frame, schema, origin, model.spec.width
    )
    latest = history.drop_duplicates("unique_id", keep="last").set_index(
        "unique_id"
    )
    running = frame.loc[frame["origin"] == origin, "unique_id"]
    if not running.isin(latest.index).all():
        raise ValueError(
            f"Each running series needs {model.spec.width} observations"
        )
    history, fields = input_scales.prepare(model, history, fields)
    cadence = _refit_schedule.Schedule(True)
    cadence.start()
    pools = training_grids.fit_pools(
        history,
        fields,
        dataclasses.replace(schema, known_by_horizon=plan),
        latest,
        pd.Series(0, index=running.to_list()),
        model,
        horizon,
        sample_weight,
        cadence,
    )
    ((_, member),) = pools
    # The issue date bounds a past forecast, but updates move this one.
    schema = dataclasses.replace(
        schema, vocabulary=fields.vocabulary, known_by_horizon=plan
    )
    return dataclasses.replace(
        member,
        _schema=input_scales.like(fields, schema),
        _reserved=frozenset(),
    )


def fit(config, model, history: pd.DataFrame, training: pd.DataFrame):
    """Trains a recipe and binds it to the series that need forecasts.

    Args:
        config: Predictor settings.
        model: Regression, neural or local recipe.
        history: Normalized rows of the forecast series.
        training: The same rows, followed by any series that ended.

    Returns:
        A fitted member whose origin follows the last date in history.
    """
    features = config.features()
    if isinstance(model, _Regression):
        method = fitted.fit_regression if training is history else _pooled_fit
        return method(training, model, horizon=config.horizon, **features)
    if isinstance(model, _Neural):
        features.pop("known_by_horizon")
        network = model.fit(training, **features)
        member = NeuralMember(network, history, config.horizon)
    elif _predictor_trained.supports(model):
        member = _predictor_trained.fit(config, model, history)
    else:
        member = LocalMember(
            model,
            history,
            config.horizon,
            config.freq,
            **training_inputs(config),
            inputs=_recipe_inputs.select(model, config),
        )
        if getattr(model, "local_days", False):
            # A saved history no longer tells which zone its dates had.
            _zones.check_local(history)
    member.validate()
    return member
