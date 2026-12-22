# SPDX-License-Identifier: SUL-1.0
"""Compare paired forecast losses at each lead with serial dependence."""

from collections import abc
import numbers

import numpy as np
import pandas as pd
from scipy import stats

from falak_ml.forecast import scoring
from falak_ml.forecast.anomalies import _Cutoff
from falak_ml.forecast.anomalies import _cutoff
from falak_ml.forecast.compare import check_grid
from falak_ml.forecast.dates import date_scores
from falak_ml.forecast.wis import interval_scores

_AXES = ["origin", "horizon", "unique_id", "model"]
_POINT = {
    "mae": "absolute_error",
    "mse": "squared_error",
    "smape": "smape",
    "direction": "direction_miss",
}
_METRICS = {*_POINT, "crps", "brier", "wis", "pinball"}


def _history(frame: pd.DataFrame, as_of: _Cutoff | None) -> pd.DataFrame:
    """Selects a complete prefix using only issue, target and release times."""
    dates = [*_AXES, "ds", "available_at"]
    if (
        not isinstance(frame, pd.DataFrame)
        or frame.empty
        or not frame.columns.is_unique
        or not set(dates + ["actual", "prediction"]).issubset(frame)
    ):
        raise ValueError("Expected historical forecast rows with releases")
    frame = frame.reset_index(drop=True)
    if as_of is None:
        return frame

    # Check the grid before filtering. A mismatched release might otherwise
    # remove only one competitor or make a whole lead disappear.
    times = frame[dates].drop_duplicates().assign(actual=0.0, prediction=0.0)
    scoring.check_times(times, history=True)
    check_grid(times.sort_values(_AXES))
    latest = times.groupby("origin")["available_at"].max().cummax()
    complete = latest.index[latest < _cutoff(as_of)]
    if complete.empty:
        raise ValueError("No complete origin released before as_of")
    return frame.loc[frame["origin"].isin(complete)]


def _losses(
    frame: pd.DataFrame, metric: str, levels: abc.Sequence[float] | None
) -> pd.DataFrame:
    """Reduces each predictive distribution to a single scalar loss."""
    if not isinstance(metric, str) or metric not in _METRICS:
        raise ValueError(f"Expected metric in {sorted(_METRICS)}")
    if metric == "wis":
        return interval_scores(
            frame, levels=(0.8,) if levels is None else levels
        )
    if levels is not None:
        raise ValueError("levels only applies to wis")
    if metric in _POINT and ("sample" in frame or "quantile" in frame):
        raise ValueError("Expected point forecasts for this metric")
    if metric in ("crps", "brier") and "sample" not in frame:
        raise ValueError("Expected samples for this metric")
    if metric == "pinball" and "quantile" not in frame:
        raise ValueError("Expected quantiles for pinball")
    rows = date_scores(frame, direction=metric == "direction")
    if metric in ("direction", "brier"):
        keys = ["unique_id", "origin"]
        if rows[[*keys, "reference"]].drop_duplicates().duplicated(keys).any():
            raise ValueError("Inconsistent reference for a series and origin")
    if metric == "pinball":
        sizes = rows.groupby("model", observed=True)["quantile"].nunique()
        if (sizes != rows["quantile"].nunique()).any():
            raise ValueError("Expected identical quantiles across models")
        rows["pinball"] = rows.groupby(_AXES, observed=True)[
            "pinball"
        ].transform("mean")
        rows = rows.drop_duplicates(_AXES)
    return rows


def paired_losses(
    frame: pd.DataFrame,
    *,
    reference: str,
    metric: str = "mae",
    levels: abc.Sequence[float] | None = None,
    as_of: _Cutoff | None = None,
) -> pd.DataFrame:
    """Pairs each model against a benchmark at every origin and lead.

    Args:
        frame: Historical forecasts covering the same grid of origins,
            series and leads for every model, including actual, available_at
            and, for samples or direction, the reference observation.
        reference: Benchmark model name.
        metric: Point loss (mae, mse, smape, direction), sample loss
            (crps, brier), pinball averaged over common quantiles, or
            wis for samples or quantiles.
        levels: Central interval coverages for wis. Defaults to (0.8,).
        as_of: Use the longest prefix of complete origins whose outcomes
            across all leads and series were published before this cutoff.

    Returns:
        One row per candidate, origin and horizon. A negative gap means
        lower loss than the benchmark. Each series has the same weight.

    Raises:
        ValueError: Incompatible grids, metric, cutoff or forecasts.
    """
    rows = _losses(_history(frame, as_of), metric, levels).sort_values(_AXES)
    check_grid(rows)
    models = list(rows["model"].unique())
    if not isinstance(reference, str) or reference not in models:
        raise ValueError("Expected a reference model from the forecasts")
    if len(models) < 2:
        raise ValueError("Expected at least one candidate model")
    n_series = rows["unique_id"].nunique()
    values = rows[_POINT.get(metric, metric)].to_numpy(dtype=np.longdouble)
    if not np.isfinite(values).all():
        raise ValueError("Loss exceeds float64")
    losses = values.reshape(-1, n_series, len(models))
    benchmark = losses[:, :, models.index(reference)]
    keys = ["origin", "horizon", "ds"]
    grid = rows.groupby(keys, as_index=False, observed=True)[
        "available_at"
    ].max()
    results = []
    for index, name in enumerate(models):
        if name != reference:
            candidate = losses[:, :, index]
            results.append(
                grid.assign(
                    model=name,
                    reference=reference,
                    metric=metric,
                    n_series=n_series,
                    loss=candidate.mean(axis=1).astype(float),
                    reference_loss=benchmark.mean(axis=1).astype(float),
                    gap=(candidate - benchmark).mean(axis=1).astype(float),
                )
            )
    return pd.concat(results, ignore_index=True)


def overlap(origins: pd.Series, ends: pd.Series) -> int:
    """Counts later issue times within each forecast window."""
    stops = origins.searchsorted(ends, side="right")
    return int(np.max(stops - np.arange(1, len(origins) + 1)))


def _bandwidth(size: int, shared: int, max_lag: int | None) -> int | None:
    """Checks a requested lag count and the number of origins."""
    if max_lag is not None:
        if (
            not isinstance(max_lag, numbers.Integral)
            or isinstance(max_lag, (bool, np.timedelta64))
            or max_lag < shared
        ):
            raise ValueError(
                f"Expected integer max_lag >= observed overlap {shared}"
            )
        max_lag = int(max_lag)
    needed = (shared if max_lag is None else max_lag) + 1
    if size < max(8, 2 * needed):
        raise ValueError(f"Need at least {max(8, 2 * needed)} origins")
    return max_lag


def cosine_error(gaps: np.ndarray, shared: int) -> tuple[float, int]:
    """Estimates the standard error of a mean with cosine transforms.

    Dividing the mean by this error gives a Student t statistic. The usual
    Newey-West error with normal critical values finds too many winners on
    short backtests. See Lazarus, Lewis, Stock and Watson, HAR Inference:
    Recommendations for Practice (2018).

    Args:
        gaps: Loss differences in time order.
        shared: Count from overlap.

    Returns:
        Standard error and its degrees of freedom.
    """
    count = len(gaps)
    # Their rule keeps few slow waves because overlapping forecasts share
    # errors. Separate forecast windows can use a wider band.
    degrees = int(0.41 * count ** (2 / 3)) if shared else count // 4
    grid = np.pi * (np.arange(count) + 0.5) / count
    waves = np.cos(np.outer(grid, np.arange(1, degrees + 1)))
    weights = np.sqrt(2 / count) * (gaps @ waves)
    return np.sqrt(np.mean(weights**2) / count), degrees


def _bartlett_error(gaps: np.ndarray, lag: int) -> float:
    """Estimates the standard error of a mean with Newey-West weights."""
    # Squared rolling sums have Bartlett cross-product weights. Pad both
    # ends to count every observation in exactly lag + 1 windows.
    sums = np.pad(gaps - gaps.mean(), (lag + 1, lag)).cumsum()
    windows = sums[lag + 1 :] - sums[: -lag - 1]
    return np.sqrt(windows @ windows / (lag + 1)) / len(gaps)


def _estimate(
    rows: pd.DataFrame, confidence: float, max_lag: int | None
) -> dict:
    """Estimates the uncertainty of a mean gap between two models."""
    shared = overlap(rows["origin"], rows["ds"])
    lag = _bandwidth(len(rows), shared, max_lag)
    gaps = rows["gap"].to_numpy(dtype=np.longdouble)
    mean = gaps.mean()
    result = {
        "n_origins": len(gaps),
        "n_series": rows["n_series"].iloc[0],
        "max_lag": lag,
        "overlap": shared,
        "loss": float(rows["loss"].to_numpy(dtype=np.longdouble).mean()),
        "reference_loss": float(
            rows["reference_loss"].to_numpy(dtype=np.longdouble).mean()
        ),
        "gap": float(mean),
        "standard_error": 0.0,
        "degrees": np.nan,
        "statistic": np.nan,
        "lower": np.nan,
        "upper": np.nan,
        "p_value": np.nan,
        "status": "constant",
    }
    scale = np.max(np.abs(gaps))
    if np.ptp(gaps) <= 8 * np.finfo(float).eps * scale:
        return result

    if lag is None:
        error, degrees = cosine_error(gaps / scale, shared)
    else:
        error, degrees = _bartlett_error(gaps / scale, lag), np.inf
    error *= scale
    if float(error) == 0:
        raise ValueError("Standard error is below float64 range")
    statistic = float(mean / error)
    margin = stats.t.ppf((1 + confidence) / 2, degrees) * error
    estimates = [error, statistic, mean - margin, mean + margin]
    if any(abs(value) > np.finfo(float).max for value in estimates):
        raise ValueError("Inference exceeds float64 range")
    result.update(
        standard_error=float(error),
        degrees=float(degrees),
        statistic=statistic,
        lower=float(mean - margin),
        upper=float(mean + margin),
        p_value=float(2 * stats.t.sf(abs(statistic), degrees)),
        status="ok",
    )
    return result


def holm(p_values: np.ndarray) -> np.ndarray:
    """Adjusts across all candidates and leads, counting constant pairs."""
    adjusted = p_values.copy()
    order = np.argsort(p_values)
    scaled = p_values[order] * np.arange(len(order), 0, -1)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(scaled))
    return adjusted


def compare_losses(
    frame: pd.DataFrame,
    *,
    reference: str,
    metric: str = "mae",
    levels: abc.Sequence[float] | None = None,
    as_of: _Cutoff | None = None,
    max_lag: int | None = None,
    confidence: float = 0.95,
) -> pd.DataFrame:
    """Tests equal predictive accuracy at each lead against one benchmark.

    Args:
        frame: Historical forecasts accepted by paired_losses. Origins
            must follow a regular issue cadence. Inference assumes weakly
            stationary loss differences and a sufficiently long series.
        reference: Benchmark model name.
        metric: Loss supported by paired_losses.
        levels: Central interval coverages for wis.
        as_of: Exclusive outcome publication cutoff.
        max_lag: Newey-West lag count in origin steps, used with normal
            critical values. Must cover overlapping forecasts. By default a
            cosine estimate with Student t values keeps false alarms near 5%
            on short backtests.
        confidence: Pointwise confidence level strictly between zero and one.

    Returns:
        Model and lead comparisons with a paired mean gap, its standard
        error and degrees of freedom, confidence limits, a two-sided
        Diebold-Mariano p-value and a Holm-adjusted p-value. Constant gaps
        have no test statistic, confidence limits or p-values.

    Raises:
        ValueError: Invalid comparisons or fewer than eight complete
            origins, or twice the lag count or overlap plus two.
    """
    if (
        not isinstance(confidence, numbers.Real)
        or isinstance(confidence, np.timedelta64)
        or not 0 < float(confidence) < 1
    ):
        raise ValueError("Expected confidence strictly between zero and one")
    pairs = paired_losses(
        frame, reference=reference, metric=metric, levels=levels, as_of=as_of
    )
    results = []
    for (model, lead), rows in pairs.groupby(
        ["model", "horizon"], observed=True
    ):
        estimates = _estimate(rows, float(confidence), max_lag)
        results.append(
            dict(
                model=model,
                reference=reference,
                horizon=lead,
                metric=metric,
                **estimates,
            )
        )
    table = pd.DataFrame(results).astype({"max_lag": "Int64"})
    table["p_holm"] = holm(table["p_value"].to_numpy())
    return table
