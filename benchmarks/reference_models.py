# SPDX-License-Identifier: SUL-1.0
"""Fit Darts and MLForecast models on the history released at each cutoff."""

from collections import abc
import importlib
import typing

import numpy as np
import pandas as pd

_KEYS = ["unique_id", "ds"]
_LAGS = (1, 2, 7, 14)
_Factory = abc.Callable[[], typing.Any]


class _Forecaster(typing.Protocol):
    """Callable model used by the panel forecast runner."""

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Predict all rows in future using only this cutoff's history."""


def _library(name: str) -> typing.Any:
    """Load an optional dependency, preserving errors from its own imports."""
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as error:
        if error.name != name:
            raise
        raise ImportError(
            f"Install {name} with uv sync --extra forecast --group benchmarks."
        ) from error


def _check_options(
    factory: _Factory | None, covariates: bool, global_model: bool = False
) -> None:
    """Require explicit flags so strings such as 'false' cannot opt in."""
    if factory is not None and not callable(factory):
        raise TypeError("factory must be callable and return a fresh model.")
    if not isinstance(covariates, bool) or not isinstance(global_model, bool):
        raise TypeError("Forecast flags must be booleans.")


def _check_lags(history: pd.DataFrame) -> None:
    """Leave at least one target to train on after constructing all lags."""
    minimum = max(_LAGS) + 1
    if history["ds"].nunique() < minimum:
        raise ValueError(
            f"The default model needs {minimum} published steps per series. "
            "Use a shorter lag in a custom model or increase the history."
        )


def _features(
    history: pd.DataFrame, future: pd.DataFrame, covariates: bool
) -> list[str]:
    """Only forward known features when the caller explicitly opts in."""
    if "y" in future:
        raise ValueError("Future data must not include the target y.")
    if not covariates:
        return []
    features = [column for column in future if column not in _KEYS]
    if not features or not set(features).issubset(history.columns):
        raise ValueError(
            "Provide known covariates for both history and future."
        )
    return features


def _order(future: pd.DataFrame, forecast: pd.DataFrame) -> np.ndarray:
    """Verify exact key coverage and return indices in the requested order."""
    expected = pd.MultiIndex.from_frame(future[_KEYS])
    actual = pd.MultiIndex.from_frame(forecast[_KEYS])
    if (
        len(actual) != len(expected)
        or not actual.is_unique
        or not expected.is_unique
    ):
        raise ValueError("Expected one forecast per series and timestamp.")
    order = actual.get_indexer(expected)
    if (order < 0).any():
        raise ValueError("Engine returned unexpected series or timestamps.")
    return order


def _align(future: pd.DataFrame, forecast: pd.DataFrame) -> pd.DataFrame:
    """Check point forecasts and restore input order and key dtypes."""
    order = _order(future, forecast)
    values = forecast["prediction"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Engine predictions must be finite.")
    return future[_KEYS].assign(prediction=values[order])


def mlforecast_model(
    factory: _Factory | None = None,
    *,
    model: str | None = None,
    covariates: bool = False,
) -> _Forecaster:
    """Build a pooled forecaster using Nixtla's MLForecast.

    Args:
        factory: Zero-argument function returning a fresh MLForecast configured
            with the panel frequency. Defaults to Ridge with lags 1, 2, 7, 14.
        model: Prediction column to select if the factory fits multiple models.
        covariates: Use the panel's known future columns as dynamic features.

    Returns:
        A callable that fits from scratch at each cutoff and predicts all IDs.

    Raises:
        TypeError: If the factory is not callable or a flag is not boolean.
        ValueError: If the requested prediction column is a panel key.
    """
    _check_options(factory, covariates)
    if model in _KEYS:
        raise ValueError("Select a prediction column, not a panel key.")

    def forecast(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Fit on released targets and forecast through any reporting delay."""
        library = _library("mlforecast")
        features = _features(history, future, covariates)
        if factory is None:
            _check_lags(history)
            linear_model = importlib.import_module("sklearn.linear_model")
            engine = library.MLForecast(
                models={"ridge": linear_model.Ridge()},
                freq=freq,
                lags=list(_LAGS),
            )
        else:
            engine = factory()

        training = history[_KEYS + ["y"] + features].sort_values(_KEYS)
        engine.fit(training, static_features=[])
        known = (
            future[_KEYS + features].sort_values(_KEYS) if features else None
        )
        output = engine.predict(h=future["ds"].nunique(), X_df=known)
        columns = [col for col in output if col not in _KEYS]
        selected = model
        if selected is None and len(columns) == 1:
            selected = columns[0]
        if selected not in columns:
            raise ValueError(
                f"Set model to a prediction column from {columns}."
            )
        points = output[_KEYS + [selected]].rename(
            columns={selected: "prediction"}
        )
        return _align(future, points)

    return forecast


def _darts_inputs(
    history: pd.DataFrame, future: pd.DataFrame, features: list[str], freq: str
) -> tuple[list[str], list, list, list]:
    """Build labeled targets and separate fit and prediction covariates."""
    library = _library("darts")
    identifiers = []
    targets = []
    past = []
    known = []
    if features:
        future_groups = future.groupby("unique_id", sort=False)
    for identifier, rows in history.groupby("unique_id", sort=False):
        identifiers.append(identifier)
        targets.append(
            library.TimeSeries.from_dataframe(
                rows, time_col="ds", value_cols="y", freq=freq
            )
        )
        if features:
            columns = ["ds"] + features
            extended = pd.concat(
                [rows[columns], future_groups.get_group(identifier)[columns]],
                ignore_index=True,
            )
            series = library.TimeSeries.from_dataframe(
                extended, time_col="ds", value_cols=features, freq=freq
            )
            past.append(series[: len(rows)])
            known.append(series)
    return identifiers, targets, past, known


def _darts_predict(
    factory: _Factory,
    global_model: bool,
    horizon: int,
    targets: list,
    past: list,
    known: list,
    *,
    num_samples: int | None = None,
) -> list:
    """Give fit only historical rows, even for known future covariates."""
    options = {} if num_samples is None else {"num_samples": num_samples}
    if global_model:
        engine = factory()
        engine.fit(
            series=targets, **({"future_covariates": past} if past else {})
        )
        return engine.predict(
            horizon,
            series=targets,
            **options,
            **({"future_covariates": known} if known else {}),
        )

    forecasts = []
    for index, target in enumerate(targets):
        engine = factory()
        engine.fit(
            target, **({"future_covariates": past[index]} if past else {})
        )
        forecasts.append(
            engine.predict(
                horizon,
                **options,
                **({"future_covariates": known[index]} if known else {}),
            )
        )
    return forecasts


def darts_model(
    factory: _Factory | None = None,
    *,
    global_model: bool = False,
    covariates: bool = False,
) -> _Forecaster:
    """Build a point forecaster using Darts.

    Args:
        factory: Zero-argument function returning a fresh Darts model. Defaults
            to LinearRegressionModel with lags -1, -2, -7, -14 and lag zero
            for known covariates when enabled.
        global_model: Fit one model across the panel. Requires a model that
            supports training on a sequence of series.
        covariates: Pass the panel's known features as future_covariates.

    Returns:
        A callable that refits the model per cutoff, locally or across all IDs.

    Raises:
        TypeError: If the factory is not callable or a flag is not boolean.
    """
    _check_options(factory, covariates, global_model)

    def default_factory() -> typing.Any:
        """Create an independent regression model for each fit."""
        models = importlib.import_module("darts.models")
        return models.LinearRegressionModel(
            lags=[-lag for lag in _LAGS],
            lags_future_covariates=[0] if covariates else None,
        )

    def forecast(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Map Darts output back to the series that produced it."""
        features = _features(history, future, covariates)
        if factory is None:
            _check_lags(history)
        identifiers, targets, past, known = _darts_inputs(
            history, future, features, freq
        )
        forecasts = _darts_predict(
            default_factory if factory is None else factory,
            global_model,
            future["ds"].nunique(),
            targets,
            past,
            known,
        )
        frames = []
        for identifier, series in zip(identifiers, forecasts, strict=True):
            points = series.to_series()
            frames.append(
                pd.DataFrame(
                    {
                        "unique_id": identifier,
                        "ds": points.index,
                        "prediction": points.to_numpy(),
                    }
                )
            )
        return _align(future, pd.concat(frames, ignore_index=True))

    return forecast
