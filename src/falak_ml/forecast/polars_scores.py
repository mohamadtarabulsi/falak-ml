# SPDX-License-Identifier: SUL-1.0
"""Score Polars forecasts and calibrate from strictly earlier releases."""

from __future__ import annotations

from collections import abc
from fractions import Fraction
import math
from typing import TYPE_CHECKING

import numpy as np

from falak_ml.forecast import _polars_bands, _validation
from falak_ml.forecast.data import _library
from falak_ml.forecast.scoring import _ordered_errors

if TYPE_CHECKING:
    import polars as pl

Coverage = float | tuple[float, ...]

_KEYS = ["model", "unique_id", "horizon"]


def validate(
    level: float | None,
    window: int | None,
    asymmetric: bool = False,
    levels: abc.Sequence[float] | None = None,
) -> Coverage | None:
    """Validate calibration settings before fitting any models."""
    if not isinstance(asymmetric, bool):
        raise ValueError("asymmetric must be a boolean")
    if levels is not None:
        if level is not None:
            raise ValueError("Choose either level or levels")
        targets = _polars_bands.coverages(levels)
        if window is not None:
            _validation.positive(window, "calibration_window")
        return targets
    if level is None:
        if asymmetric:
            raise ValueError("asymmetric intervals require a level")
        if window is not None:
            raise ValueError("calibration_window requires a level")
        return None
    if not isinstance(level, (float, np.floating)) or not 0 < level < 1:
        raise ValueError("Expected a level strictly between zero and one")
    if window is not None:
        _validation.positive(window, "calibration_window")

    return level


def ranks(count: int, coverage: Fraction, signed: bool) -> tuple[int, int]:
    """Return zero-based lower and upper indices, or count for no support."""
    if not signed:
        index = math.ceil(coverage * (count + 1)) - 1
        return index, index
    # Split noncoverage equally across tails. Signed residuals can shift
    # both bounds to the same side of the original prediction.
    tail = (1 - coverage) / 2
    rank = math.floor(tail * (count + 1))
    return (rank - 1, count - rank) if rank else (count, count)


def expand(rows: pl.DataFrame, level: Coverage) -> pl.DataFrame:
    """Repeat predictions in the requested coverage order."""
    if isinstance(level, tuple):
        targets = _library("polars").DataFrame({"level": level})
        return rows.join(targets, how="cross", maintain_order="left_right")
    return rows


def intervals(
    backtest: pl.DataFrame,
    future: pl.DataFrame,
    level: Coverage,
    window: int | None,
    asymmetric: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Keep row positions while sorting released errors by arrival."""
    engine = _library("polars")
    predictions = engine.concat([backtest.select(future.columns), future])
    rows = predictions.with_row_index().group_by(_KEYS).agg("index")
    history = (
        backtest.with_row_index()
        .filter(engine.col("y").is_not_null())
        .sort("available_at", "origin")
        .group_by(_KEYS)
        .agg("index")
    )
    groups = rows.join(history, on=_KEYS, how="inner", suffix="_source")
    # Raw Int64 avoids rounding nanosecond timestamps or large integer ticks.
    origins = predictions["origin"].cast(engine.Int64).to_numpy()
    releases = backtest["available_at"].cast(engine.Int64).to_numpy()
    points = predictions["prediction"].to_numpy()
    levels = level if isinstance(level, tuple) else (level,)
    quantiles = [Fraction(str(value)) for value in levels]
    limit = None if window is None else min(int(window), backtest.height)
    upper = np.full((len(points), len(levels)), np.nan)
    lower = np.full_like(upper, np.nan)
    counts = np.zeros(len(points), dtype=np.int64)
    # Every window of a given length uses the same finite-sample ranks.
    cache = {}
    try:
        with np.errstate(over="raise"):
            errors = (
                backtest["y"].to_numpy() - backtest["prediction"].to_numpy()
            )
            if not asymmetric:
                np.abs(errors, out=errors)
            for target, source in groups.select(
                "index", "index_source"
            ).iter_rows():
                for position, ordered in _ordered_errors(
                    releases[source], errors[source], origins[target], limit
                ):
                    row = target[position]
                    count = len(ordered)
                    counts[row] = count
                    if count not in cache:
                        cache[count] = [
                            ranks(count, q, asymmetric) for q in quantiles
                        ]
                    for col, (lo, hi) in enumerate(cache[count]):
                        if hi < count:
                            lower[row, col] = (
                                ordered[lo] if asymmetric else -ordered[lo]
                            )
                            upper[row, col] = ordered[hi]
            bounds = engine.DataFrame(
                {
                    "lower": (points[:, None] + lower).ravel(),
                    "upper": (points[:, None] + upper).ravel(),
                    "n_calibration": np.repeat(counts, len(levels)),
                },
                nan_to_null=True,
            )
    except FloatingPointError as error:
        raise ValueError("Forecast intervals exceed float64 range") from error
    backtest = expand(backtest, level)
    future = expand(future, level)
    return (
        backtest.hstack(bounds.head(backtest.height)),
        future.hstack(bounds.tail(future.height)),
    )


def scores(backtest: pl.DataFrame) -> pl.DataFrame:
    """Pool released rows and report undefined metrics as null."""
    engine = _library("polars")
    actual = engine.col("y")
    error = (engine.col("prediction") - actual).abs()
    peak = engine.when(error.max() > 0).then(error.max()).otherwise(1.0)
    normalized = error / peak
    mae = normalized.mean() * peak
    scale = actual.abs().max()
    absolute = (actual.abs() / scale).mean() * scale
    metrics = {
        "n": actual.count(),
        "mae": mae,
        "rmse": (normalized**2).mean().sqrt() * peak,
        "wape": engine.when(scale > 0).then(mae / absolute),
    }
    if "lower" in backtest.columns:
        lower, upper = engine.col("lower"), engine.col("upper")
        width = engine.when(actual.is_not_null()).then(upper - lower)
        metrics.update(
            n_intervals=width.count(),
            coverage=actual.is_between(lower, upper).mean(),
            mean_width=width.mean(),
        )
    keys = ["model", "level"] if "level" in backtest.columns else ["model"]
    result = backtest.group_by(keys).agg(**metrics)
    if any(
        (~col.is_finite()).any()
        for col in result
        if col.dtype == engine.Float64
    ):
        raise ValueError("Forecast metrics exceed float64 range")
    return result.sort(["mae", *keys], nulls_last=True)
