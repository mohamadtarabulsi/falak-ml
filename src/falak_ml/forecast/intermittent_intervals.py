# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Copyright 2019 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# Adapted from AutoGluon 1.6.4, timeseries/models/local/statsforecast.py,
# AbstractConformalizedStatsForecastModel and
# AbstractStatsForecastIntermittentDemandModel.
# Changes: native point models, release-aware refits, shorter real validation
# windows when needed, per-item error pools and long-format quantiles.
"""Estimates intermittent demand intervals from rolling forecast errors."""

from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _distributions
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast._types import Forecaster
from falak_ml.forecast import _validation
from falak_ml.forecast.intermittent import _estimate
from falak_ml.forecast.intermittent import intermittent


def _published(history: pd.DataFrame, panel: features.Panel) -> np.ndarray:
    """Counts the contiguous published prefix at each historical date."""
    times = history[["unique_id", "ds"]].reset_index(drop=True)
    times["released"] = (
        times["ds"] if panel.releases is None else panel.releases
    )
    times = times.sort_values(["unique_id", "ds"])
    prefixes = []
    for _, group in times.groupby("unique_id", observed=True, sort=False):
        # Later releases cannot bridge a hole in a regular demand history.
        dates = pd.DatetimeIndex(group["ds"])
        releases = pd.DatetimeIndex(group["released"].cummax())
        prefixes.append(releases.searchsorted(dates, side="left"))
    return np.stack(prefixes)


def _offsets(nonconf_scores: np.ndarray, levels: np.ndarray) -> np.ndarray:
    """Applies AutoGluon's pooled, finite-sample quantile rank."""
    n = len(nonconf_scores)
    alpha = 1 - np.abs(2 * levels - 1)
    q_sign = np.sign(2 * levels - 1)
    ehat = np.quantile(
        nonconf_scores,
        q=np.clip(
            np.ceil((1 - alpha) * (n + 1)) / n,
            a_min=0.0,
            a_max=1.0,
        ),
        method="lower",
    )
    return q_sign * ehat


@dataclasses.dataclass(frozen=True)
class _Intervals:
    """Refits a constant per-period demand rate at each calibration origin."""

    method: str
    options: dict[str, Any]
    levels: tuple[float, ...]
    max_windows: int

    def _point(self, y: np.ndarray) -> float:
        """Matches the scaling and bounds of the point model."""
        scale = y.max()
        rate = _estimate(self.method, y / (scale or 1.0), **self.options)
        return min(rate, 1.0) * scale

    def _scores(
        self, y: np.ndarray, published: np.ndarray, h: int
    ) -> np.ndarray:
        """Uses complete windows or one shorter window for short histories."""
        minimum = self.options.get("period") or 1
        start = int(published.searchsorted(minimum))
        test_length = min(len(y) - start, h * self.max_windows)
        if test_length < 1:
            raise ValueError(
                "Need released history before at least one calibration target."
            )
        h = min(h, test_length)
        cutoffs = range(-h, -test_length - 1, -h)
        nonconf_scores = np.full((len(cutoffs), h), np.nan)
        for i, cutoff in enumerate(cutoffs):
            forecast = self._point(y[: published[cutoff]])
            forecast_horizon = (
                y[cutoff:] if cutoff + h == 0 else y[cutoff : cutoff + h]
            )
            nonconf_scores[i] = np.abs(forecast - forecast_horizon)
        return nonconf_scores.ravel()

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Calibrates each series independently and restores input order."""
        panel = features.target_panel(history, future, freq)
        if (panel.targets < 0).any():
            raise ValueError("Intermittent demand must be nonnegative.")
        dates = pd.DatetimeIndex(panel.keys["ds"].iloc[: panel.horizon])
        origin = pd.Timestamp(future.attrs.get("forecast_origin", dates[0]))
        # Delay-bridging rows are predicted but never count toward the horizon.
        horizon = panel.horizon - dates.get_loc(origin)
        published = _published(history, panel)
        levels = np.asarray(self.levels)
        forecasts = []
        for y, counts in zip(panel.targets, published, strict=True):
            errors = self._scores(y, counts, horizon)
            with np.errstate(over="ignore"):
                values = self._point(y) + _offsets(errors, levels)
            if not np.isfinite(values).all():
                raise ValueError("Demand intervals exceed the numeric range.")
            forecasts.append(values.clip(min=0.0))
        matrix = np.repeat(forecasts, panel.horizon, axis=0)
        order = panel.keys.index.argsort()
        rows = _distributions.expand(panel.keys.iloc[order], "quantile", levels)
        rows["prediction"] = matrix[order].ravel()
        return rows


def intermittent_quantiles(
    method: str = "croston",
    *,
    quantiles: abc.Sequence[float] = (0.05, 0.5, 0.95),
    max_windows: int = 5,
    **options: Any,
) -> Forecaster:
    """Builds a quantile model for use with probabilistic().

    Args:
        method: Any point model accepted by intermittent().
        quantiles: Distinct levels in (0, 1). Level 0.5 returns the point rate.
        max_windows: Maximum nonoverlapping calibration windows per series.
        **options: Point model parameters such as alpha, beta or period.

    Returns:
        A model that pools absolute errors over leads within each series,
        clips lower bounds at zero and caps radii at the largest error.
        Short calibration histories can yield substantial undercoverage.
    """
    model = intermittent(method, **options)
    levels = _validation.levels(quantiles)
    if levels is None:
        raise ValueError("Expected quantiles strictly between zero and one")
    return _Intervals(
        model.method,
        model.options,
        tuple(levels),
        _validation.positive(max_windows, "max_windows"),
    )
