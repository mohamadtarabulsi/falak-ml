# SPDX-License-Identifier: SUL-1.0
"""Assess sample distributions and marginal quantiles at each horizon."""

from collections import abc

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import _distributions
from falak_ml.forecast import scoring

_INDEX = ["unique_id", "origin", "horizon"]
_DIRECTIONS = ["p_down", "p_flat", "p_up"]


def _matrix(
    frame: pd.DataFrame, *, history: bool
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Checks a single model and groups draws in label order."""
    label, levels = _distributions.labels(frame)
    if not {*_INDEX, "ds", "prediction"}.issubset(frame.columns):
        raise ValueError("Missing distribution columns")
    rows = frame.sort_values([*_INDEX, label], ignore_index=True)
    size = len(levels)
    if len(rows) % size or not np.array_equal(
        rows[label], np.tile(levels, len(rows) // size)
    ):
        raise ValueError("Expected the same distribution labels for each date")
    keep = [
        name
        for name in [
            *_INDEX,
            "ds",
            "model",
            "reference",
            "actual",
            "available_at",
            "bridge",
            "train_end",
            "n_train",
        ]
        if name in rows
    ]
    dates = rows[keep].iloc[::size].reset_index(drop=True)
    repeated = dates.iloc[np.arange(len(rows)) // size].reset_index(drop=True)
    if not repeated.equals(rows[keep]):
        raise ValueError("Inconsistent metadata across distribution labels")
    scoring.check_times(rows.iloc[::size], history=history)
    values = _arrays.numeric(
        rows["prediction"].to_numpy(), (len(rows),), "prediction"
    ).reshape(-1, size)
    _distributions.check_crossing(values, label)
    return dates, levels, values


def _probabilities(dates: pd.DataFrame, values: np.ndarray) -> np.ndarray:
    """Uses the last available value as the reference for every lead."""
    if "reference" not in dates:
        raise ValueError("Direction probabilities require a reference")
    previous = _arrays.numeric(
        dates["reference"].to_numpy(), (len(dates),), "reference"
    )[:, None]
    return np.column_stack(
        [
            np.mean(values < previous, axis=1),
            np.mean(values == previous, axis=1),
            np.mean(values > previous, axis=1),
        ]
    )


def _models(frame: pd.DataFrame) -> abc.Iterator[pd.DataFrame]:
    """Keeps models with different sample counts separate."""
    _distributions.labels(frame)
    if "model" not in frame or frame["model"].isna().any():
        raise ValueError("Expected named distributions")
    for _, rows in frame.groupby("model", sort=False, observed=True):
        yield rows


def direction_probabilities(frame: pd.DataFrame) -> pd.DataFrame:
    """Computes down, flat and up frequencies for each set of samples.

    Args:
        frame: Sample output of probabilistic or paths. Each lead is
            compared with the latest published target at forecast time.

    Returns:
        One row per series, model, origin and horizon with p_down, p_flat
        and p_up. Historical results retain the observed outcome.
    """
    results = []
    for rows in _models(frame):
        if "sample" not in rows:
            raise ValueError("Direction probabilities require sample forecasts")
        dates, _, values = _matrix(rows, history="actual" in rows)
        dates[_DIRECTIONS] = _probabilities(dates, values)
        results.append(dates)
    return pd.concat(results, ignore_index=True)


def _sample_scores(
    dates: pd.DataFrame, actual: np.ndarray, values: np.ndarray
) -> pd.DataFrame:
    """Computes fair CRPS and the three-class Brier score."""
    size = values.shape[1]
    # Leaving out each draw's zero distance to itself keeps the expected score
    # the same for any count. The order-statistic form avoids a quadratic
    # pairwise distance matrix.
    weights = (2.0 * np.arange(size) + 1 - size) / (size * max(size - 1, 1))
    residuals = values - actual[:, None]
    dates["crps"] = (
        np.abs(residuals).mean(axis=1) - np.sort(residuals) @ weights
    )
    probs = _probabilities(dates, values)
    dates[_DIRECTIONS] = probs
    reference = dates["reference"].to_numpy(dtype=float)
    outcome = np.column_stack(
        [actual < reference, actual == reference, actual > reference]
    )
    dates["brier"] = np.sum((probs - outcome) ** 2, axis=1)
    return dates


def distribution_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Returns losses for individual outcomes before any group averaging."""
    results = []
    for rows in _models(frame):
        dates, levels, values = _matrix(rows, history=True)
        actual = _arrays.numeric(
            dates["actual"].to_numpy(), (len(dates),), "actual"
        )
        try:
            with np.errstate(over="raise", invalid="raise"):
                if "sample" in rows:
                    results.append(_sample_scores(dates, actual, values))
                else:
                    table = _distributions.expand(dates, "quantile", levels)
                    table["prediction"] = values.ravel()
                    errors = actual[:, None] - values
                    table["pinball"] = np.maximum(
                        levels * errors, (levels - 1) * errors
                    ).ravel()
                    table["coverage"] = (errors <= 0).ravel()
                    results.append(table)
        except FloatingPointError as error:
            raise ValueError("Distribution error exceeds float64") from error
    return pd.concat(results, ignore_index=True)


def distribution_scores(
    frame: pd.DataFrame, *, by: abc.Sequence[str] = ()
) -> pd.DataFrame:
    """Scores historical forecasts, counting each origin and lead once.

    Args:
        frame: Historical sample or quantile output of probabilistic.
        by: Optional additional grouping by unique_id or horizon.

    Returns:
        For samples, mean fair CRPS and multiclass direction Brier score
        (range zero to two). Fair CRPS has the same expected value for any
        number of samples and can fall below zero for a single outcome. For
        each quantile, mean pinball loss and the fraction of actuals at or
        below that forecast. Each row also records n, the number of evaluated
        outcomes.
    """
    if (
        not isinstance(by, abc.Sequence)
        or isinstance(by, str)
        or not all(key in ("unique_id", "horizon") for key in by)
        or len(set(by)) != len(by)
    ):
        raise ValueError("Group by unique_id or horizon")
    keys = ["model", *by]
    metrics = ["crps", "brier"]
    if "quantile" in frame:
        keys.append("quantile")
        metrics = ["pinball", "coverage"]
    grouped = distribution_rows(frame).groupby(keys, observed=True)
    result = grouped[metrics].mean()
    if not np.isfinite(result.to_numpy()).all():
        raise ValueError("Distribution average exceeds float64")
    result.insert(0, "n", grouped.size())
    return result.reset_index()
