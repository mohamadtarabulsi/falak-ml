# SPDX-License-Identifier: SUL-1.0
"""Compares forecast errors with paired blocks of consecutive origins."""

import math

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml import comparison
from falak_ml import training
from falak_ml.forecast import scoring

_AXES = ["origin", "horizon", "unique_id", "model"]


def _check_coverage(frame: pd.DataFrame, ragged: bool) -> None:
    """Requires a row for each model on every expected target."""
    # check_times rejects duplicate keys, so equality proves full coverage.
    if ragged:
        targets = len(frame[["origin", "horizon", "unique_id"]].value_counts())
        if targets * frame["model"].nunique() != len(frame):
            raise ValueError("Expected complete forecasts from every model")
    elif math.prod(frame[key].nunique() for key in _AXES) != len(frame):
        raise ValueError("Expected a complete model, origin, ID and lead grid")


def check_grid(frame: pd.DataFrame, *, ragged: bool = False) -> None:
    """Requires identical target dates and observations on a complete grid.

    With ragged, a series can miss some dates as long as every model does.
    """
    _check_coverage(frame, ragged)
    dates = frame[["origin", "horizon", "ds"]].drop_duplicates()
    if dates.duplicated(["origin", "horizon"]).any():
        raise ValueError("Models and IDs must share target dates")
    first = dates["horizon"] == 1
    if (first != (dates["origin"] == dates["ds"])).any():
        raise ValueError("Horizon 1 must start at the forecast origin")
    for group in ("origin", "horizon"):
        previous = dates.groupby(group)["ds"].shift()
        if (dates["ds"] <= previous).any():
            raise ValueError(
                "Target dates must increase with origins and leads"
            )

    target = ["unique_id", "ds"]
    truth = [*target, "actual"]
    if "available_at" in frame:
        truth.append("available_at")
    if frame[truth].drop_duplicates().duplicated(target).any():
        raise ValueError("Inconsistent outcomes or release times for a target")


def _ordered(backtest: pd.DataFrame, reference: str) -> pd.DataFrame:
    """Validates the comparison and establishes a deterministic row order."""
    if not isinstance(backtest, pd.DataFrame) or "actual" not in backtest:
        raise ValueError("Expected a backtest DataFrame with actual outcomes")
    frame = backtest.reset_index(drop=True)
    scoring.check_times(frame, history="available_at" in frame)
    names = set(frame["model"])
    if not isinstance(reference, str) or reference not in names:
        raise ValueError("Expected a reference model from the backtest")
    if len(names) < 2:
        raise ValueError("Expected at least one candidate and a reference")
    for name in ("prediction", "actual"):
        frame[name] = _arrays.numeric(
            frame[name].to_numpy(), (len(frame),), name
        )
    ordered = frame.sort_values(_AXES)
    check_grid(ordered)
    return ordered


def _misses(frame: pd.DataFrame) -> np.ndarray:
    """Ensures all models and leads use the same last observation."""
    misses = scoring.direction_misses(frame)
    keys = ["origin", "unique_id"]
    if frame[[*keys, "reference"]].drop_duplicates().duplicated(keys).any():
        raise ValueError("Inconsistent reference for a series and origin")
    return misses


def _paired_rows(
    actual: np.ndarray,
    estimates: np.ndarray,
    baseline: np.ndarray,
    origins: pd.DatetimeIndex,
) -> training.Evaluation:
    """Keeps all series and leads at an origin in one bootstrap unit."""
    width = len(actual) // len(origins)
    rows = tuple(
        training.Prediction(
            fold=fold,
            row=row,
            decision_time=origin,
            actual=float(actual[row]),
            prediction=float(estimates[row]),
            reference=float(baseline[row]),
        )
        for fold, origin in enumerate(origins)
        for row in range(fold * width, (fold + 1) * width)
    )
    return training.Evaluation(
        predictions=rows,
        folds=len(origins),
        metric="Mean absolute error",
        score=training.score(rows, "regression"),
    )


def compare(
    backtest: pd.DataFrame,
    *,
    reference: str,
    block_size: int,
    direction: bool = False,
    confidence: float = 0.95,
    resamples: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    """Estimates paired error gaps with a circular moving-block bootstrap.

    Every series and lead gets equal weight within an origin. Each draw
    resamples consecutive origins, keeping all their series and leads
    together. Using the same seed pairs the draws across comparisons.

    Args:
        backtest: Rows from forecast.backtest or Run.backtest. Each model
            needs the same complete grid of origins, series and horizons.
        reference: Name of a model in the backtest to compare against.
        block_size: Number of consecutive forecast origins in each block.
        direction: Compare directional miss rates. A forecast misses if
            its move from the last observed value differs from the actual
            move (up, down or flat). The reference column must contain
            this last value for each series and origin.
        confidence: Nominal two-sided interval coverage, strictly in (0, 1).
        resamples: At least 100 draws with at least one expected per tail.
        seed: Nonnegative integer for reproducible block starts.

    Returns:
        One row per other model, sorted by the gap then model name.
        The gap is mae_gap in target units by default or miss_rate_gap
        in fractions with direction=True.
        Negative gaps favor the candidate. lower and upper are pointwise
        percentile bounds for each gap, based on n_origins forecast dates.

    Raises:
        ValueError: Invalid settings, mismatched backtests or fewer than
            two complete blocks of distinct forecast origins.
    """
    if not isinstance(direction, bool):
        raise ValueError("direction must be a boolean")
    frame = _ordered(backtest, reference)
    gap = "miss_rate_gap" if direction else "mae_gap"
    origins = pd.DatetimeIndex(frame["origin"].unique()).tz_localize("UTC")
    # Sorting by model last lets us pair predictions without a many-way join.
    models = list(frame["model"].unique())
    if direction:
        # Absolute loss against zero is one for a miss and zero for a hit.
        predictions = _misses(frame).reshape(-1, len(models))
        actual = np.zeros(len(predictions))
    else:
        predictions = frame["prediction"].to_numpy().reshape(-1, len(models))
        actual = frame["actual"].to_numpy()[:: len(models)]
    baseline = predictions[:, models.index(reference)]
    records = []
    for column, name in enumerate(models):
        if name == reference:
            continue
        result = comparison.paired(
            _paired_rows(actual, predictions[:, column], baseline, origins),
            block_size=block_size,
            confidence=confidence,
            resamples=resamples,
            seed=seed,
        )
        records.append(
            {
                "model": name,
                "reference": reference,
                "n_origins": result.timestamps,
                gap: result.difference,
                "lower": result.lower,
                "upper": result.upper,
            }
        )
    return pd.DataFrame(records).sort_values([gap, "model"], ignore_index=True)
