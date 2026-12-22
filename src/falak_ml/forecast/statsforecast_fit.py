# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Darts 0.48.1, Copyright 2019 Unit8 SA.
# darts/models/forecasting/sf_model.py (predict and forward dispatch)
# Changes: one snapshot per series, publication gates, unchanged prefixes
# and ordered covariates across repeated forecasts.
"""Use fitted statistical parameters at successive forecast origins."""

from collections import abc
import copy
import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast._types import ForecasterBase
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast import _validation
from falak_ml.forecast import panel
from falak_ml.forecast import pipeline
from falak_ml.forecast import statsforecast_models
from falak_ml.forecast.data import DataSource

_KEYS = ["unique_id", "ds"]


@dataclasses.dataclass(frozen=True, eq=False)
class FittedStatsForecast(ForecasterBase):
    """Holds independent local fits from fit_statsforecast().

    A run can reuse this object from its first fit origin onward. Later
    observations enter each forward pass without mutating the saved fits.
    """

    origin: pd.Timestamp
    freq: str
    known: tuple[str, ...]
    _prototype: Any = dataclasses.field(repr=False)
    _levels: np.ndarray | None = dataclasses.field(repr=False)
    _history: pd.DataFrame = dataclasses.field(repr=False)
    _models: tuple[Any, ...] = dataclasses.field(repr=False)

    def _forecast(self, index, target, horizon, options):
        """Dispatches to a local fit without sharing mutable filter state."""
        model = copy.deepcopy(self._models[index])
        if len(target) * len(self._models) == len(self._history):
            if self.known:
                options.pop("X")
                options["X"] = options.pop("X_future")
            return model.predict(h=horizon, **options)
        if not callable(getattr(model, "forward", None)):
            raise ValueError(
                "This model has no forward() method. Refit for new data."
            )
        return model.forward(y=target, h=horizon, **options)

    def _check(self, history, future, freq):
        """Rejects changes to the information on which parameters depend."""
        if freq != self.freq:
            raise ValueError("Frequency differs from the fitted frequency.")
        columns = [*_KEYS, *self.known]
        for frame in (history, future):
            if (
                not isinstance(frame, pd.DataFrame)
                or frame.empty
                or not frame.columns.is_unique
                or set(frame) - {"y"} != set(columns)
            ):
                raise ValueError("Expected the fitted columns and covariates.")
        if "y" not in history or "y" in future:
            raise ValueError("Only history must include y.")
        origin = future.attrs.get("forecast_origin", future["ds"].min())
        if pd.isna(origin) or origin < self.origin:
            raise ValueError("Cannot forecast before the fit origin.")
        aligned = history[[*_KEYS, "y", *self.known]]
        stop = self._history["ds"].max()
        prefix = aligned.loc[aligned["ds"] <= stop].sort_values(_KEYS)
        if any(
            not np.array_equal(prefix[name], self._history[name])
            for name in self._history
        ):
            raise ValueError(
                "History must preserve all fitted series, dates and values."
            )
        return aligned, future[columns]

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Forecasts a checked window from run() or probabilistic()."""
        history, future = self._check(history, future, freq)
        predict = statsforecast_models.make_predictor(
            self._prototype,
            bool(self.known),
            self._levels,
            fitted=self._forecast,
        )
        return predict(history, future, freq=freq)

    def predict(self, data: DataSource, *, horizon: int) -> pd.DataFrame:
        """Forecasts the next periods using an unchanged or extended panel.

        Args:
            data: Full history, including the original training prefix.
                For covariate models append future rows with a blank target
                and known_at strictly before the forecast origin.
            horizon: Positive number of future periods per series.

        Returns:
            Point or quantile forecasts, excluding publication delay rows.
        """
        prepared = panel.prepare(data, freq=self.freq, known=self.known)
        origin = prepared.next_date
        history, future = prepared.window(origin, horizon)
        rows = self(history, future, freq=self.freq)
        return rows.loc[rows["ds"] >= origin].reset_index(drop=True)


def fit_statsforecast(
    data: DataSource,
    model: Any,
    *,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    quantiles: abc.Sequence[float] | None = None,
) -> FittedStatsForecast:
    """Fits a StatsForecast estimator per series on a shared released prefix.

    Args:
        data: Regular panel with ds, y and optional unique_id and available_at.
        model: Configured StatsForecast estimator with fit and predict.
            Forecasting after new observations requires forward support.
        freq: Positive pandas frequency.
        known: Regressors in fitting order. Requires known_at on every row.
        quantiles: Whole-percent central interval endpoints as probabilities.
            Omit to forecast the conditional mean.

    Returns:
        An independent snapshot for predict(), run() or probabilistic().
    """
    prepared = panel.prepare(data, freq=freq, known=known)
    levels = _validation.levels(quantiles)
    statsforecast_models.make_predictor(model, bool(prepared.known), levels)
    if not callable(getattr(model, "fit", None)):
        raise TypeError("Expected a StatsForecast estimator with fit().")
    history = pipeline.published_history(prepared, prepared.next_date)
    matrix = features.make_panel(history, None, freq, calendar=False)
    fits = []
    for target, inputs in zip(matrix.targets, matrix.known, strict=True):
        options = {"X": inputs.copy()} if prepared.known else {}
        fit = copy.deepcopy(model).fit(y=target.copy(), **options)
        if not callable(getattr(fit, "predict", None)):
            raise TypeError("The fitted model must provide predict().")
        fits.append(fit)
    return FittedStatsForecast(
        prepared.next_date,
        freq,
        prepared.known,
        copy.deepcopy(model),
        None if levels is None else levels.copy(),
        history,
        tuple(fits),
    )
