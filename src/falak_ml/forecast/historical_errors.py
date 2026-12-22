# SPDX-License-Identifier: SUL-1.0
"""Historical forecast residuals on the original issue and release calendar."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import _validation
from falak_ml.forecast import ranking
from falak_ml.forecast import scoring
from falak_ml.forecast.anomalies import _Cutoff, _cutoff
from falak_ml.forecast.components import Components
from falak_ml.forecast.distribution import _matrix, _models
from falak_ml.forecast.regression_cv import RegressionBacktest
from falak_ml.forecast.runner import Run
from falak_ml.forecast.scoring import _errors, _values

_Metric = str | abc.Callable[[np.ndarray, np.ndarray], np.ndarray]
_BATCH = ["model", "unique_id", "origin"]
_COLUMNS = [*_BATCH, "horizon", "ds", "available_at", "actual", "prediction"]


def _median(frame: pd.DataFrame) -> pd.DataFrame:
    """Reduces one distribution to its median for each forecast target."""
    dates, levels, values = _matrix(frame, history=True)
    if "quantile" in frame:
        if 0.5 not in levels:
            raise ValueError("Expected the median quantile (0.5)")
        center = values[:, np.searchsorted(levels, 0.5)]
    else:
        # The midpoint of two valid extreme draws can overflow a direct sum.
        with np.errstate(over="ignore"):
            center = np.median(values, axis=1)
        overflow = ~np.isfinite(center)
        if overflow.any():
            center[overflow] = 2 * np.median(values[overflow] / 2, axis=1)
    return dates.assign(prediction=center)


def _check_targets(rows: pd.DataFrame) -> None:
    """Requires a single truth per target and one ordered grid per origin."""
    truth = ["unique_id", "ds"]
    labels = rows[[*truth, "actual", "available_at"]].drop_duplicates()
    if labels.duplicated(truth).any():
        raise ValueError("Conflicting actual or available_at for the same date")
    keys = ["unique_id", "origin", "horizon"]
    dates = rows[[*keys, "ds"]].drop_duplicates().sort_values(keys)
    prior = dates.groupby(keys[:2], observed=True)["ds"].shift()
    if dates.duplicated(keys).any() or (dates.ds <= prior).any():
        raise ValueError("Inconsistent target dates for the forecast horizons")


def _history(source: Run | RegressionBacktest | pd.DataFrame) -> pd.DataFrame:
    """Selects held-out forecasts and normalizes their row order."""
    if isinstance(source, Run):
        source = source.backtest
    elif isinstance(source, RegressionBacktest):
        source = source.predictions
    if (
        not isinstance(source, pd.DataFrame)
        or source.empty
        or not source.columns.is_unique
        or "fold_origin" in source
    ):
        raise ValueError("Expected a nonempty out-of-sample backtest")
    rows = source.reset_index(drop=True)
    if "sample" in rows or "quantile" in rows:
        rows = pd.concat(
            [_median(part) for part in _models(rows)], ignore_index=True
        )
    scoring.check_times(rows, history=True)
    ranking.check_training_time(rows)
    rows = rows[_COLUMNS].copy()
    rows["actual"] = _values(rows, "actual")
    rows["prediction"] = _values(rows, "prediction")
    _check_targets(rows)
    return rows.sort_values([*_BATCH, "horizon"], ignore_index=True)


def _score(rows: pd.DataFrame, metric: _Metric) -> np.ndarray:
    """Scores released observations in the same order as the residuals."""
    if callable(metric):
        values = metric(
            rows.actual.to_numpy(copy=True), rows.prediction.to_numpy(copy=True)
        )
    elif isinstance(metric, str) and metric == "absolute":
        values = np.abs(rows.residual.to_numpy())
    elif isinstance(metric, str) and metric == "squared":
        with np.errstate(over="ignore"):
            values = np.square(rows.residual.to_numpy())
    else:
        raise ValueError("Expected 'absolute', 'squared' or a pointwise metric")
    return _arrays.numeric(values, (len(rows),), "metric scores")


def _summary(rows: pd.DataFrame, by: str) -> pd.DataFrame:
    """Scales each group before averaging or squaring large values."""
    keys = ["model", by]
    values = ["residual"]
    if "score" in rows:
        values.append("score")
    data = rows[[*keys, *values]].copy()
    data[values] = data[values].abs()
    scales = (
        data.groupby(keys, observed=True)[values].transform("max").replace(0, 1)
    )
    data[values] = rows[values] / scales
    data["absolute"] = data.residual.abs()
    data["squared"] = data.residual.pow(2)
    grouped = data.groupby(keys, observed=True)
    means = grouped.mean()
    scale = scales.groupby([rows[key] for key in keys], observed=True).first()
    result = pd.DataFrame(
        {
            "n": grouped.size(),
            "mean_residual": means.residual * scale.residual,
            "mae": means.absolute * scale.residual,
            "rmse": np.sqrt(means.squared) * scale.residual,
        }
    )
    if "score" in rows:
        result["mean_score"] = means.score * scale.score
    return result.reset_index()


@dataclasses.dataclass(frozen=True)
class ResidualReport:
    """One row per issued forecast and summaries for each model.

    Attributes:
        rows: Forecast keys, release time, actual, prediction, signed
            residual and optional pointwise score.
        by_series: Summary for each model and series.
        by_origin: Summary for each model and issue time.
        by_horizon: Summary for each model and lead.
    """

    rows: pd.DataFrame
    by_series: pd.DataFrame
    by_origin: pd.DataFrame
    by_horizon: pd.DataFrame

    def to_components(
        self,
        *,
        model: str | None = None,
        horizon: int | None = None,
        origin: _Cutoff | None = None,
        value: str = "residual",
    ) -> Components:
        """Returns one aligned residual or score series per component.

        Select a single model and either a fixed lead across forecast
        dates or a single forecast origin. Each selected series must cover
        the same target dates. Label release times follow the values.
        """
        part = self.rows
        if value not in ("residual", "score") or value not in part:
            raise ValueError("Expected residual or a recorded score")
        if model is not None:
            part = part.loc[part.model == model]
        if horizon is not None:
            part = part.loc[
                part.horizon == _validation.positive(horizon, "horizon")
            ]
        if origin is not None:
            part = part.loc[part.origin == _cutoff(origin)]
        if part.empty or part.model.nunique() != 1:
            raise ValueError("Select forecasts for one model")
        if part.horizon.nunique() > 1 and part.origin.nunique() > 1:
            raise ValueError("Select one horizon or one origin")
        return Components.from_frame(
            part[["unique_id", "ds", "available_at", value]], value=value
        )


def residuals(
    backtest: Run | RegressionBacktest | pd.DataFrame,
    *,
    metric: _Metric | None = None,
    as_of: _Cutoff | None = None,
    last_points_only: bool = False,
) -> ResidualReport:
    """Reports actual minus prediction for each historical forecast.

    Args:
        backtest: Forecast run, regression backtest or held-out point,
            sample or quantile rows. Distributions use the median.
        metric: Optional "absolute", "squared" or callable accepting
            actual and prediction vectors and returning one score per row.
        as_of: Include only outcomes released strictly before this UTC
            timestamp. By default include every historical outcome.
        last_points_only: Keep only the largest recorded horizon for each
            model, series and origin before applying the release cutoff.

    Returns:
        Residuals and model summaries. Overlapping forecasts count once
        per issue, even when they share the same observation.

    Raises:
        ValueError: Invalid forecasts, no eligible observations or invalid
            pointwise scores.
    """
    if not isinstance(last_points_only, bool):
        raise ValueError("Expected a boolean last_points_only")
    rows = _history(backtest)
    if last_points_only:
        rows = rows.drop_duplicates(_BATCH, keep="last")
    if as_of is not None:
        rows = rows.loc[rows.available_at < _cutoff(as_of)]
    if rows.empty:
        raise ValueError("No released outcomes for the selected forecasts")
    rows = rows.reset_index(drop=True)
    rows["residual"] = -_errors(rows)
    if metric is not None:
        rows["score"] = _score(rows, metric)
    return ResidualReport(
        rows,
        _summary(rows, "unique_id"),
        _summary(rows, "origin"),
        _summary(rows, "horizon"),
    )
