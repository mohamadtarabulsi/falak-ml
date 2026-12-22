# SPDX-License-Identifier: SUL-1.0
"""Inspect losses at individual forecast dates and issue times."""

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import distribution
from falak_ml.forecast import scoring


def _signs(values: np.ndarray, reference: np.ndarray) -> np.ndarray:
    """Classifies changes without subtracting large values."""
    return np.select(
        [values < reference, values > reference], ["down", "up"], "flat"
    )


def _point_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Computes signed, absolute, squared and percentage errors per row."""
    scoring.check_times(frame, history=True)
    result = frame.reset_index(drop=True).copy()
    size = (len(frame),)
    actual = _arrays.numeric(frame["actual"].to_numpy(), size, "actual")
    point = _arrays.numeric(frame["prediction"].to_numpy(), size, "prediction")
    errors = point - actual
    result["error"] = errors
    result["absolute_error"] = np.abs(errors)
    result["squared_error"] = errors**2
    result["smape"] = scoring.percentage_errors(point, actual)
    if "lower" in frame or "upper" in frame:
        lower, upper = scoring.bounds(frame)
        observed = np.isfinite(lower)
        inside = (lower <= actual) & (actual <= upper)
        result["covered"] = pd.array(inside, dtype="boolean")
        result.loc[~observed, "covered"] = pd.NA
        result["width"] = upper - lower
    return result


def date_scores(
    frame: pd.DataFrame, *, direction: bool = False
) -> pd.DataFrame:
    """Returns losses keyed by model, series, origin, target date and lead.

    Args:
        frame: Historical point, sample or quantile forecasts with actual
            outcomes and publication dates. Samples also require reference.
        direction: Add up, flat or down from reference, plus a miss flag
            for each point or quantile. Samples always include direction
            probabilities and Brier loss. With this flag they also include
            the observed direction.

    Returns:
        Point forecasts retain all rows with signed error (prediction minus
        actual), absolute and squared errors, sMAPE and, when bounds are
        present, inclusive coverage and width. Quantile rows carry pinball
        loss and coverage. Each set of samples becomes one CRPS and Brier
        row, preserving overlapping origins for the same target date.

    Raises:
        ValueError: Invalid forecasts, times, bounds or numeric overflow.
    """
    if not isinstance(direction, bool):
        raise ValueError("direction must be a boolean")
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Expected nonempty historical forecasts")
    try:
        with np.errstate(over="raise", invalid="raise"):
            if "sample" in frame or "quantile" in frame:
                result = distribution.distribution_rows(frame)
            else:
                result = _point_rows(frame)
    except FloatingPointError as error:
        raise ValueError("Forecast loss exceeds float64 range") from error
    if direction:
        if "reference" not in result:
            raise ValueError("Direction requires a reference")
        reference = _arrays.numeric(
            result["reference"].to_numpy(), (len(result),), "reference"
        )
        actual = result["actual"].to_numpy(dtype=float)
        result["actual_direction"] = _signs(actual, reference)
        if "sample" not in frame:
            point = result["prediction"].to_numpy(dtype=float)
            result["predicted_direction"] = _signs(point, reference)
            result["direction_miss"] = scoring.wrong_way(
                point, actual, reference
            )
    return result
