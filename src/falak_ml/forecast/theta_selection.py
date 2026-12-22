# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Darts 0.48.1, Copyright 2019 Unit8 SA.
# darts/models/forecasting/theta.py (FourTheta.select_best_model)
# Changes include rolling validation and support for RMSE.
"""Selects generalized Theta settings by rolling or in-sample error."""

from collections import abc
import dataclasses
import itertools

import numpy as np
import pandas as pd

from falak_ml.forecast._types import ForecasterBase
from falak_ml.forecast import _regression_features as features
from falak_ml.forecast import _validation
from falak_ml.forecast.four_theta import _number, _predict, four_theta


def _grid(thetas, period, positive):
    """Omits combinations that coincide by definition or require positivity."""
    seasonal = ["none"]
    combinations = ["additive"]
    trends = ["linear"]
    if period != 1:
        seasonal.append("additive")
        if positive:
            seasonal.append("multiplicative")
    if positive:
        combinations.append("multiplicative")
        trends.append("exponential")
    for theta, seasonality, combination, trend in itertools.product(
        thetas, seasonal, combinations, trends
    ):
        if (theta == 1 and trend != "linear") or (
            theta in (0, 1) and combination != "additive"
        ):
            continue
        yield dict(
            theta=theta,
            seasonality=seasonality,
            combination=combination,
            trend=trend,
        )


def _released(history, shape, origin):
    """Finds when each consecutive panel prefix became fully observable."""
    times = history.attrs.get("forecast_releases", history["ds"])
    if "available_at" in history:
        if "forecast_releases" in history.attrs:
            raise ValueError("Supply only one source of release dates")
        times = history["available_at"]
    releases = pd.DatetimeIndex(pd.to_datetime(times, utc=True)).tz_convert(
        None
    )
    dates = pd.DatetimeIndex(history["ds"])
    if (
        len(releases) != len(dates)
        or releases.hasnans
        or (releases < dates).any()
        or (releases >= origin).any()
    ):
        raise ValueError(
            "Expected release dates from ds up to, excluding, origin"
        )
    order = (
        history.reset_index(drop=True).sort_values(["unique_id", "ds"]).index
    )
    latest = releases.take(order).to_numpy().reshape(shape).max(axis=0)
    return pd.DatetimeIndex(np.maximum.accumulate(latest))


def _cuts(history, future, panel, windows, step):
    """Replays the outer horizon at earlier origins, allowing release gaps."""
    dates = pd.DatetimeIndex(panel.keys["ds"].unique())
    origin = future.attrs.get("forecast_origin", dates[0])
    if not isinstance(origin, pd.Timestamp) or origin not in dates:
        raise ValueError("Expected forecast_origin on the future grid")
    releases = _released(history, panel.targets.shape, origin)
    if windows == "fitted":
        return []
    horizon = panel.horizon - dates.get_loc(origin)
    width = step or horizon
    first = panel.targets.shape[1] - horizon - (windows - 1) * width
    if first < 1:
        raise ValueError(
            "Insufficient history for FourTheta validation windows"
        )
    grid = pd.DatetimeIndex(history["ds"].unique()).sort_values()
    cuts = []
    for fold in range(windows):
        start = first + fold * width
        train = releases.searchsorted(grid[start], side="left")
        if train == 0:
            raise ValueError("No released history for a FourTheta inner window")
        cuts.append((train, start, start + horizon))
    return cuts


@dataclasses.dataclass(frozen=True)
class _FourThetaSearch(ForecasterBase):
    """A per-series search recipe with an inspectable ranking."""

    thetas: tuple[float, ...]
    period: int | None
    windows: int | str
    step: int | None
    metric: str
    normalize: bool
    alpha: float | None
    # Searches pickled by version 0.7 have no such field.
    legacy: bool = True

    def _evaluate(self, values, horizon, cuts, settings):
        """Fits each inner prefix and refits on the entire outer history."""
        options = dict(
            settings,
            period=self.period,
            normalize=self.normalize,
            alpha=self.alpha,
            legacy=self.legacy,
        )
        errors = []
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            for train, start, stop in cuts:
                forecast = _predict(values[:train], stop - train, **options)
                errors.append(forecast[start - train :] - values[start:stop])
            prediction = _predict(values, horizon, fitted=not cuts, **options)
            if not cuts:
                errors.append(prediction[:-horizon] - values)
            differences = np.concatenate(errors)
            if self.metric == "mae":
                score = np.abs(differences).mean()
            else:
                score = np.sqrt(np.mean(np.square(differences)))
        if not np.isfinite(score) or not np.isfinite(prediction).all():
            raise ValueError("Non-finite FourTheta result")
        return score, prediction

    def _search(self, history, future, freq, diagnostics=False):
        """Uses identical folds for every candidate in the ranking."""
        observed = history.drop(columns="available_at", errors="ignore")
        panel = features.aligned_panel(observed, future, freq, calendar=False)
        cuts = _cuts(history, future, panel, self.windows, self.step)
        rows = []
        predictions = []
        fits = []
        for key, values in zip(panel.keys["unique_id"].unique(), panel.targets):
            best_score = np.inf
            best = None
            winner = None
            ranked = []
            for settings in _grid(self.thetas, self.period, values.min() > 0):
                try:
                    score, prediction = self._evaluate(
                        values, panel.horizon, cuts, settings
                    )
                except (ValueError, FloatingPointError):
                    # Reject the entire setting if even one fold is infeasible.
                    continue
                ranked.append(dict(unique_id=key, **settings, score=score))
                if score < best_score:
                    best_score = score
                    best = prediction
                    winner = settings
            if best is None:
                raise ValueError(f"No valid FourTheta candidate for {key!r}")
            predictions.append(best[-panel.horizon :])
            if diagnostics:
                if cuts:
                    # Refit only the winner so diagnostics cannot alter ranking.
                    best = _predict(
                        values,
                        panel.horizon,
                        **winner,
                        period=self.period,
                        normalize=self.normalize,
                        alpha=self.alpha,
                        legacy=self.legacy,
                        fitted=True,
                    )
                fits.append(best[: len(values)])
            ranked.sort(key=lambda row: row["score"])
            for rank, row in enumerate(ranked, start=1):
                rows.append(dict(row, rank=rank))
        if diagnostics:
            keys = history[["unique_id", "ds"]].reset_index(drop=True)
            keys = keys.sort_values(["unique_id", "ds"])
            keys["actual"] = panel.targets.ravel()
            keys["fitted"] = np.concatenate(fits)
            keys["residual"] = keys["actual"] - keys["fitted"]
            return keys.sort_index()
        panel.keys["prediction"] = np.concatenate(predictions)
        return panel.keys.sort_index(), pd.DataFrame(rows)

    def scores(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Returns settings, errors and ranks for each ID."""
        return self._search(history, future, freq)[1]

    def fitted_values(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Returns each winner's training fit in the original history order.

        The columns are unique_id, ds, actual, fitted and residual (actual
        minus fitted). The full training history informs trend, smoothing
        and seasonal parameters. Use backtest to measure forecast errors.
        """
        return self._search(history, future, freq, diagnostics=True)

    def __call__(
        self, history: pd.DataFrame, future: pd.DataFrame, *, freq: str
    ) -> pd.DataFrame:
        """Predicts all future rows, including any publication gap."""
        return self._search(history, future, freq)[0]


def select_four_theta(
    *,
    thetas: abc.Sequence[float] = (1.0, 2.0, 3.0),
    period: int | None = None,
    windows: int | str = 3,
    step: int | None = None,
    metric: str = "mae",
    normalize: bool = True,
    alpha: float | None = None,
    legacy: bool = False,
) -> _FourThetaSearch:
    """Selects a FourTheta model per series, using rolling forecasts by default.

    Args:
        thetas: Unique nonnegative curvature candidates, in tie-break order.
        period: Seasonal period, one to disable, or None to infer per fit.
        windows: Number of earlier validation origins in each training history.
            Use "fitted" to minimize in-sample errors on released observations.
            This needs no inner holdouts and can favor overfitting.
        step: Periods between origins. Defaults to the scored forecast length.
        metric: "mae" or "rmse", pooled over validation or fitted errors.
        normalize: Rescale each training prefix before fitting.
        alpha: Fixed smoothing rate or None to fit on each training prefix.
        legacy: Estimate the season as version 0.7 did, see four_theta.

    Returns:
        A point forecaster with scores and fitted_values methods, both taking
        history, future and freq. Rolling origins forecast from the latest
        contiguous history released across all series. Use
        prepare(...).window(..., include_releases=True) when calling directly
        with reporting delays. Historical available_at is also accepted.

    Raises:
        ValueError: Invalid grid, smoothing or window options, insufficient
            released history at prediction time, or no valid model.
    """
    four_theta(period=period, normalize=normalize, alpha=alpha, legacy=legacy)
    if (
        not isinstance(thetas, (abc.Sequence, np.ndarray))
        or isinstance(thetas, np.ndarray)
        and thetas.ndim != 1
    ):
        raise ValueError("Expected a sequence of thetas")
    grid = tuple(_number(value, "theta") for value in thetas)
    if not grid or len(grid) != len(set(grid)):
        raise ValueError("Expected at least one theta with no duplicates")
    if metric not in ("mae", "rmse"):
        raise ValueError("Expected metric 'mae' or 'rmse'")
    if isinstance(windows, str) and windows == "fitted":
        if step is not None:
            raise ValueError("step requires rolling windows")
    else:
        windows = _validation.positive(windows, "windows")
    if step is not None:
        step = _validation.positive(step, "step")
    return _FourThetaSearch(
        grid, period, windows, step, metric, normalize, alpha, legacy
    )
