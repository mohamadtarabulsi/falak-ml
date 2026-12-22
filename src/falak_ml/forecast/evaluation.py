# SPDX-License-Identifier: SUL-1.0
"""Compare point forecasts and distributions with lead-specific weights."""

from collections import abc

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import _blends_grid
from falak_ml.forecast import _distributions
from falak_ml.forecast import _validation
from falak_ml.forecast import panel
from falak_ml.forecast import scoring
from falak_ml.forecast.compare import check_grid
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.distribution import _matrix, _models

_KEYS = ["origin", "horizon", "unique_id", "model"]
_COLUMNS = [*_KEYS, "ds", "available_at", "actual", "reference", "prediction"]


def _levels(frames: tuple[pd.DataFrame, ...]) -> np.ndarray:
    """Picks one common set of quantiles for distributions and sample paths."""
    levels = None
    for frame in frames:
        if (
            not isinstance(frame, pd.DataFrame)
            or frame.empty
            or not frame.columns.is_unique
            or "reference" not in frame
        ):
            raise ValueError("Expected nonempty forecast frames with reference")
        if "quantile" in frame:
            _, current = _distributions.labels(frame)
            if 0.5 not in current:
                raise ValueError("Include quantile 0.5 for point comparisons")
            if levels is not None and not np.array_equal(levels, current):
                raise ValueError("Models must share the same quantiles")
            levels = current
    return np.array([0.1, 0.5, 0.9]) if levels is None else levels


def _distribution(
    frame: pd.DataFrame, levels: np.ndarray
) -> abc.Iterator[pd.DataFrame]:
    """Reduces each distribution to its median and twice mean pinball loss."""
    for model in _models(frame):
        rows, labels, values = _matrix(model, history=True)
        if "sample" in model:
            values = np.quantile(values, levels, axis=1).T
        elif not np.array_equal(levels, labels):
            raise ValueError("Models must share the same quantiles")
        rows["prediction"] = values[:, np.searchsorted(levels, 0.5)]
        actual = _arrays.numeric(
            rows["actual"].to_numpy(), (len(rows),), "actual"
        )
        error = actual[:, None].astype(np.longdouble) - values
        losses = np.where(error > 0, levels * error, (levels - 1) * error)
        rows["loss"] = 2 * losses.mean(axis=1)
        yield rows[[*_COLUMNS, "loss"]]


def _grid(frames: tuple[pd.DataFrame, ...]) -> pd.DataFrame:
    """Checks pairing before excluding any zero-weight horizons."""
    levels = _levels(frames)
    parts = []
    names = set()
    for frame in frames:
        if "quantile" in frame or "sample" in frame:
            parts.extend(_distribution(frame, levels))
        else:
            scoring.check_times(frame, history=True)
            parts.append(frame[_COLUMNS].assign(loss=np.nan))
        if names.intersection(frame["model"]):
            raise ValueError("Use distinct model names across frames")
        names.update(frame["model"])
    for part in parts:
        part.attrs.clear()
        for name in ("actual", "reference", "prediction"):
            part[name] = _arrays.numeric(
                part[name].to_numpy(), (len(part),), name
            )
    rows = pd.concat(parts, ignore_index=True)
    scoring.check_times(rows, history=True)
    rows = rows.sort_values(_KEYS, ignore_index=True)
    check_grid(rows)
    if rows["horizon"].nunique() != rows["horizon"].max():
        raise ValueError("Expected horizons starting at 1 without gaps")
    key = ["unique_id", "origin"]
    if rows[[*key, "reference"]].drop_duplicates().duplicated(key).any():
        raise ValueError("Inconsistent reference at a forecast origin")
    return rows


def _scales(
    rows: pd.DataFrame, data: pd.DataFrame, period: int
) -> tuple[np.ndarray, np.ndarray]:
    """Looks up seasonal absolute and quadratic means at each release cutoff."""
    ids = pd.Index(data["unique_id"].unique())
    series = rows["unique_id"].astype(str)
    if set(series) != set(ids):
        raise ValueError("History must cover the same series as the forecasts")
    targets = rows[["ds", "actual", "available_at"]].assign(unique_id=series)
    overlap = targets.drop_duplicates().merge(
        data, on=["unique_id", "ds"], suffixes=("", "_history")
    )
    if (overlap["y"] != overlap["actual"]).any() or (
        overlap["available_at_history"] != overlap["available_at"]
    ).any():
        raise ValueError("History must agree on outcomes and release times")

    # A late label blocks every subsequent date in the common training panel.
    releases = data["available_at"].to_numpy().reshape(len(ids), -1)
    published = np.maximum.accumulate(releases.max(axis=0))
    stop = np.searchsorted(published, rows["origin"].to_numpy(), side="left")
    if period >= stop.max():
        return np.zeros(len(rows)), np.zeros(len(rows))
    values = data["y"].to_numpy(dtype=np.longdouble).reshape(len(ids), -1)
    values = values[:, : stop.max()]
    differences = values[:, period:] - values[:, :-period]
    count = np.maximum(stop - period, 0)
    index = ids.get_indexer(series)

    def average(errors: np.ndarray) -> np.ndarray:
        """Returns zero for empty windows so their ratios remain undefined."""
        totals = np.pad(np.cumsum(errors, axis=1), ((0, 0), (1, 0)))
        return totals[index, count] / np.maximum(count, 1)

    return average(np.abs(differences)), np.sqrt(average(differences**2))


def _metrics(group: pd.DataFrame, extended: bool) -> dict:
    """Aggregates positive-weight rows, with pooled volume denominators."""
    weights = group["weight"].to_numpy(dtype=np.longdouble)
    point = group["prediction"].to_numpy(dtype=np.longdouble)
    actual = group["actual"].to_numpy(dtype=np.longdouble)
    loss = group["loss"].to_numpy(dtype=np.longdouble)
    misses = scoring.wrong_way(point, actual, group["reference"].to_numpy())
    error = point - actual

    def mean(values: np.ndarray) -> np.longdouble:
        return np.average(values, weights=weights)

    def rms(values: np.ndarray) -> np.longdouble:
        return np.sqrt(mean(values**2))

    volume = mean(np.abs(actual))
    mae = mean(np.abs(error))
    result = {
        "n": len(group),
        "mae": mae,
        "rmse": rms(error),
        "bias": mean(error),
        "smape": mean(scoring.percentage_errors(point, actual)),
        "wape": mae / volume if volume else np.nan,
        "rmsle": (
            rms(np.log1p(point) - np.log1p(actual))
            if min(point.min(), actual.min()) >= 0
            else np.nan
        ),
        "n_misses": int(misses.sum()),
        "miss_rate": mean(misses),
        "direction_accuracy": mean(~misses),
        "mql": mean(loss),
        "wql": mean(loss) / volume if volume else np.nan,
    }
    if "scale" in group:
        scale = group["scale"].to_numpy()
        quadratic = group["quadratic"].to_numpy()
        missing = int(np.count_nonzero((scale == 0) | (quadratic == 0)))
        result.update(
            n_unscaled=missing,
            mase=np.nan if missing else mean(np.abs(error) / scale),
            rmsse=np.nan if missing else rms(error / quadratic),
            sql=np.nan if missing else mean(loss / scale),
        )
    if extended:
        center = mean(actual)
        span = np.ptp(actual)
        mse = mean(error**2)
        maeb = mae + abs(result["bias"])
        result.update(
            mse=mse,
            maeb=maeb,
            wapeb=maeb / volume if volume else np.nan,
            mape=100 * mean(np.abs(error / actual)) if actual.all() else np.nan,
            ope=100 * abs(result["bias"] / center) if center else np.nan,
            cv=100 * result["rmse"] / center if center > 0 else np.nan,
            marre=100 * mae / span if span else np.nan,
            r2=1 - mse / mean((actual - center) ** 2) if span else np.nan,
            # Each row contributes the length of its covered tolerance interval.
            autc=(
                mean(np.maximum(0, 1 - 2 * np.abs(error) / span))
                if span
                else np.nan
            ),
        )
        if "scale" in group:
            result["msse"] = result["rmsse"] ** 2
    for key, value in result.items():
        if isinstance(value, np.floating):
            if abs(value) > np.finfo(float).max:
                raise ValueError(f"{key} exceeds float64 range")
            result[key] = float(value)
    return result


def _aggregate(
    group: pd.DataFrame, extended: bool, series_average: bool
) -> dict:
    """Averages complete per-series metrics, preserving undefined ratios."""
    if not series_average:
        return _metrics(group, extended)
    scores = [
        _metrics(group.iloc[loc], extended)
        for loc in scoring.positions(group, ("unique_id",)).values()
    ]
    counts = {"n", "n_misses", "n_unscaled"}
    return {
        key: (
            sum(row[key] for row in scores)
            if key in counts
            else float(
                np.mean([row[key] for row in scores], dtype=np.longdouble)
            )
        )
        for key in scores[0]
    }


def evaluate(
    frame: pd.DataFrame,
    *others: pd.DataFrame,
    horizon_weight: abc.Sequence[float] | None = None,
    history: DataSource | None = None,
    seasonal_period: int = 1,
    freq: str = "D",
    by: abc.Sequence[str] = (),
    extended: bool = False,
    series_average: bool = False,
) -> pd.DataFrame:
    """Compares models on the same historical forecast grid.

    Args:
        frame: Backtest rows with actual, reference and release times.
            Distributions use the median for value and direction metrics.
        *others: Additional point, quantile or sample backtests. Use distinct
            model names and a common quantile grid containing the median.
        horizon_weight: Nonnegative weights in order from lead 1. The default
            weights every lead equally. Zero excludes a lead after validation.
        history: Source panel for seasonal scales. Supply original release
            times for delayed labels. Only the common prefix released strictly
            before each forecast origin contributes to that origin's scales.
        seasonal_period: Number of steps in a seasonal difference.
        freq: Frequency of the history panel.
        by: Optional additional grouping columns, unique_id and/or horizon.
        extended: Include MSE, MAEB, WAPEB, MAPE, OPE, CV, MARRE, R-squared,
            area under the tolerance curve and, with history, MSSE.
        series_average: Give each series equal weight after scoring it
            separately. Counts still add. Undefined scores propagate.

    Returns:
        One row per model and group. Rates and mean errors use the supplied
        weights. Counts refer to included rows. Undefined ratios are NaN.
        MASE, RMSSE and SQL appear only when history is supplied.

    Raises:
        ValueError: Invalid grid, unavailable median, weights or history.
    """
    if not isinstance(extended, bool) or not isinstance(series_average, bool):
        raise ValueError("extended and series_average must be booleans")
    keys = _blends_grid.labels(by, "by")
    if set(keys).difference(("unique_id", "horizon")):
        raise ValueError("Group by unique_id and/or horizon")
    period = _validation.positive(seasonal_period, "seasonal_period")
    try:
        with np.errstate(over="raise", invalid="raise"):
            rows = _grid((frame, *others))
            size = rows["horizon"].nunique()
            weights = (
                np.ones(size)
                if horizon_weight is None
                else _arrays.numeric(horizon_weight, (size,), "horizon_weight")
            )
            if (weights < 0).any() or not weights.any():
                raise ValueError("Use nonnegative weights with a positive sum")
            rows["weight"] = weights[rows["horizon"].to_numpy(dtype=int) - 1]
            if history is not None:
                data = panel.prepare(history, freq=freq).frame
                rows["scale"], rows["quadratic"] = _scales(rows, data, period)
            rows = rows.loc[rows["weight"] > 0]
            groups = ("model", *keys)
            return pd.DataFrame(
                [
                    {
                        **dict(zip(groups, key)),
                        **_aggregate(
                            rows.iloc[indices], extended, series_average
                        ),
                    }
                    for key, indices in _blends_grid.groups(
                        rows, groups
                    ).items()
                ]
            )
    except FloatingPointError as exc:
        raise ValueError("Numeric overflow while evaluating forecasts") from exc
