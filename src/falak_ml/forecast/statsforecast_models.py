# SPDX-License-Identifier: SUL-1.0
"""Fits individual StatsForecast estimators on released panel histories."""

from collections import abc
import copy
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _distributions
from falak_ml.forecast import _per_series
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast import _validation


def _coverage(quantiles: np.ndarray) -> np.ndarray:
    """Maps tail probabilities to central intervals in whole percent."""
    raw = np.abs(200 * quantiles - 100)
    levels = np.rint(raw).astype(int)
    if (
        not np.allclose(raw, levels, atol=1e-10, rtol=0)
        or np.any(levels >= 100)
        or np.any((levels == 0) & (quantiles != 0.5))
        or len(set(zip(levels, quantiles < 0.5))) < len(levels)
    ):
        raise ValueError("Quantiles must correspond to whole-percent levels.")
    return levels


def _vector(
    output: abc.Mapping[str, Any], key: str, horizon: int
) -> np.ndarray:
    """Checks each native output separately so broadcasting cannot hide gaps."""
    if key not in output:
        raise ValueError(f"StatsForecast model did not return {key}.")
    values = np.asarray(output[key])
    if (
        values.shape != (horizon,)
        or values.dtype.kind not in "iuf"
        or not np.isfinite(values).all()
    ):
        raise ValueError(f"Expected {horizon} finite values for {key}.")
    return values.astype(float)


def _bounds(
    output: abc.Mapping[str, Any], levels: list[int], horizon: int
) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Checks both endpoints and rejects ambiguous zero-width intervals."""
    bounds = {}
    for level in levels:
        lower = _vector(output, f"lo-{level}", horizon)
        upper = _vector(output, f"hi-{level}", horizon)
        if level == 0 and not np.array_equal(lower, upper):
            raise ValueError("Native intervals do not identify the median.")
        bounds[level] = lower, upper
    columns = [bounds[level][0] for level in reversed(levels)]
    columns.extend(bounds[level][1] for level in levels)
    _distributions.check_crossing(np.column_stack(columns), "quantile")
    return bounds


def make_predictor(
    model: Any,
    covariates: bool,
    quantiles: np.ndarray | None,
    *,
    fitted: abc.Callable | None = None,
) -> Forecaster:
    """Snapshots the configuration and keeps every series fit independent."""
    if isinstance(model, type) or not callable(
        getattr(model, "forecast", None)
    ):
        raise TypeError(
            "Provide a StatsForecast model instance with forecast()."
        )
    if not isinstance(covariates, bool):
        raise TypeError("covariates must be a boolean.")
    if covariates and not getattr(model, "uses_exog", False):
        raise ValueError("Model does not support exogenous features.")
    prototype = copy.deepcopy(model)
    coverage = None if quantiles is None else _coverage(quantiles)

    def predict(
        history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Fits through the last available target, including any release gap."""
        panel = features.make_panel(
            history, future, freq, calendar=False, use_known=covariates
        )
        horizon = panel.horizon
        if covariates and not panel.known.shape[2]:
            raise ValueError("Supply at least one known covariate.")
        intervals = getattr(prototype, "prediction_intervals", None)
        if (
            coverage is not None
            and intervals is not None
            and intervals.h != horizon
        ):
            raise ValueError(
                "ConformalIntervals.h must equal the forecast horizon "
                "including the publication gap."
            )

        def fit(target, known, index):
            """Calls the estimator on one series."""
            options = {}
            if covariates:
                options.update(
                    X=known[:-horizon].copy(), X_future=known[-horizon:].copy()
                )
            if coverage is not None:
                levels = sorted(set(coverage.tolist()))
                options["level"] = levels.copy()
            if fitted is None:
                output = copy.deepcopy(prototype).forecast(
                    y=target.copy(), h=horizon, **options
                )
            else:
                output = fitted(index, target.copy(), horizon, options)
            if not isinstance(output, abc.Mapping):
                raise ValueError(
                    "Expected a StatsForecast forecast dictionary."
                )
            if coverage is None:
                return _vector(output, "mean", horizon)
            bounds = _bounds(output, levels, horizon)
            columns = [
                bounds[level][int(q > 0.5)]
                for level, q in zip(coverage, quantiles, strict=True)
            ]
            return np.column_stack(columns)

        predictions = _per_series.each(
            panel, fit, panel.targets, panel.known, range(len(panel.targets))
        )
        order = np.argsort(panel.keys.index)
        values = np.concatenate(predictions)[order]
        rows = panel.keys.sort_index()
        if quantiles is not None:
            rows = _distributions.expand(rows, "quantile", quantiles)
        return rows.assign(prediction=values.ravel())

    return predict


def statsforecast_model(model: Any, *, covariates: bool = False) -> Forecaster:
    """Fits a StatsForecast model per series and returns its point forecast.

    Args:
        model: Configured instance from statsforecast.models, such as
            AutoTBATS(season_length=[7, 365]). Each call uses a private copy
            per series and invokes its one-shot forecast method.
        covariates: Pass every known feature as X and X_future. Requires a
            model advertising support for exogenous regressors.

    Returns:
        A point model for run(), including forecasts across release delays.
    """
    return make_predictor(model, covariates, None)


def statsforecast_quantiles(
    model: Any,
    *,
    quantiles: abc.Sequence[float] = (0.1, 0.9),
    covariates: bool = False,
) -> Forecaster:
    """Returns native central interval endpoints as quantile forecasts.

    Args:
        model: Configured StatsForecast model with prediction intervals.
            For conformal intervals set h to the entire grid length per series.
        quantiles: Distinct probabilities corresponding to integer percent
            coverage. A median requires coinciding level-zero endpoints.
        covariates: Enable known regressors as in statsforecast_model().

    Returns:
        A model for probabilistic(), preserving the requested quantile order.
    """
    requested = _validation.levels(quantiles)
    if requested is None:
        raise ValueError("Provide quantiles for StatsForecast.")
    return make_predictor(model, covariates, requested.copy())
