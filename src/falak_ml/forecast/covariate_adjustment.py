# SPDX-License-Identifier: SUL-1.0
"""Learn a pooled covariate effect and forecast the remaining signal."""

import dataclasses
from typing import Any

import numpy as np
import pandas as pd
from sklearn import base
from sklearn import linear_model
from sklearn import pipeline
from sklearn import preprocessing

from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _distributions
from falak_ml.forecast import _observed
from falak_ml.forecast import _output
from falak_ml.forecast import _pooled
from falak_ml.forecast import _ragged
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast import _shared
from falak_ml.forecast import _zones
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast.regression import _checked

_KEYS = ["unique_id", "ds"]


def _design(history: pd.DataFrame, panel: features.Panel) -> np.ndarray:
    """Append each series' static columns to all dates, including the bridge."""
    observed, schema = _observed.attach(history)
    values = panel.known
    if schema is not None:
        if schema.past:
            raise ValueError(
                "Adjustment accepts known and static inputs only. "
                "Use covariate_regression for lagged past features."
            )
        fixed = (
            observed.sort_values(_KEYS).iloc[:: panel.targets.shape[1]].copy()
        )
        for name, levels in schema.vocabulary:
            fixed[name] = _ragged.coded(fixed[name], levels)
        static = schema.fixed(fixed)
        rows = np.broadcast_to(
            static[:, None], (*values.shape[:2], static.shape[1])
        )
        values = np.concatenate((values, rows), axis=2)
    if not values.shape[2]:
        raise ValueError("Expected at least one known or static covariate")
    return values


def _grid(history: pd.DataFrame, panel: features.Panel) -> pd.DataFrame:
    """Align release dates with the ordered residual history."""
    rows = history[_KEYS].reset_index(drop=True).sort_values(_KEYS)
    rows.attrs.clear()
    if panel.releases is not None or panel.known_at is not None:
        dates = pd.DatetimeIndex(history["ds"])
        targets = dates if panel.releases is None else panel.releases
        known = dates if panel.known_at is None else panel.known_at
        releases = pd.DatetimeIndex(np.maximum(targets, known)).take(rows.index)
        rows.attrs["forecast_releases"] = _shared.Shared(releases)
    return _zones.noted(rows.reset_index(drop=True), history)


def _restore(
    grid: pd.DataFrame,
    result: pd.DataFrame,
    effect: np.ndarray,
    scale: np.ndarray,
) -> pd.DataFrame:
    """Undo an affine transformation on points or distributions."""
    if isinstance(result, pd.DataFrame) and (
        "quantile" in result or "sample" in result
    ):
        label, levels = _distributions.labels(result)
        values = _distributions.align(grid, result, label, levels)
        output = _distributions.expand(grid, label, levels)
    else:
        values = _output.aligned(grid, result)[:, None]
        output = grid.copy()
    with np.errstate(over="ignore", invalid="ignore"):
        restored = effect.reshape(-1, 1) + values * scale.reshape(-1, 1)
    if not np.isfinite(restored).all():
        raise ValueError("Expected finite adjusted forecasts")
    output["prediction"] = restored.ravel()
    return output


@dataclasses.dataclass(frozen=True)
class _Adjustment:
    """Clone and refit the pooled estimator for each outer training window."""

    forecaster: Forecaster
    estimator: Any
    scale: bool

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        panel = features.make_panel(history, future, freq, False)
        rows = _grid(history, panel)
        design = _design(history, panel)
        targets = panel.targets
        center = np.zeros((len(targets), 1))
        divisor = np.ones_like(center)
        if self.scale:
            targets, center, divisor = _pooled.standardize(targets)
        count = targets.shape[1]
        width = design.shape[2]
        train = design[:, :count].reshape(-1, width)
        model = base.clone(self.estimator)
        errors.call("fit", model.fit, train.copy(), targets.flatten())
        fitted = _checked(model, train).reshape(targets.shape)
        ahead = design[:, count:].reshape(-1, width)
        baseline = _checked(model, ahead).reshape(len(targets), -1)
        with np.errstate(over="ignore", invalid="ignore"):
            residuals = targets - fitted
            effect = center + divisor * baseline
        if not np.isfinite(residuals).all() or not np.isfinite(effect).all():
            raise ValueError("Expected finite residuals and covariate effects")
        rows["y"] = residuals.ravel()
        grid = panel.keys.reset_index(drop=True)
        result = self.forecaster(rows, grid.copy(), freq=freq)
        return _restore(
            grid, result, effect, np.broadcast_to(divisor, effect.shape)
        )


def adjust_covariates(
    forecaster: Forecaster, *, estimator: Any = None, scale: bool = True
) -> Forecaster:
    """Forecast residuals after regressing on known and static inputs.

    Args:
        forecaster: A point, quantile or sample forecaster for real-valued
            residuals. It receives only time keys and historical residuals.
        estimator: A cloneable scikit-learn regressor for the pooled effect.
            Defaults to ridge regression with standardized input features.
        scale: Standardize each target series before fitting the regression
            and residual model. Returned forecasts use the original units.

    Returns:
        A forecaster for dense panels in run, backtest or probabilistic.
        The regression refits at each outer origin. Residuals within that
        window are in-sample. Evaluate the full pipeline at held-out origins.
    """
    if not callable(forecaster) or not isinstance(scale, bool):
        raise ValueError("Expected a callable forecaster and boolean scale")
    if estimator is None:
        estimator = pipeline.make_pipeline(
            preprocessing.StandardScaler(), linear_model.Ridge()
        )
    if not all(
        callable(getattr(estimator, name, None)) for name in ("fit", "predict")
    ):
        raise ValueError("Expected a regressor with fit and predict")
    return _Adjustment(forecaster, base.clone(estimator), scale)
