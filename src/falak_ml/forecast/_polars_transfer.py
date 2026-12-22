# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Nixtla MLForecast 1.1.0, Apache License 2.0.
# Source: mlforecast/conformal_prediction.py (_add_signed_transfer_intervals).
# Modified for per-ID released scores, exact finite-sample ranks and Polars.
"""Reuse frozen forecasts on a disjoint panel with local calibration."""

from __future__ import annotations

import dataclasses
from fractions import Fraction
from typing import TYPE_CHECKING

from falak_ml.forecast import (
    _polars_calendar,
    _polars_recalibrate,
    polars_input,
    polars_scores,
    polars_state,
)
from falak_ml.forecast.data import _library
from falak_ml.forecast.polars_cv import released

if TYPE_CHECKING:
    import polars as pl

    from falak_ml.forecast.polars_fitted import PolarsFitted

# This module constructs states for the same frozen estimators as PolarsFitted.
# pylint: disable=protected-access
_KEYS = ["model", "unique_id", "horizon"]


def recalibrate(
    source: PolarsFitted,
    history: polars_input.Source,
    cutoff: int,
    windows: int,
    step: int,
) -> tuple[pl.DataFrame, PolarsFitted]:
    """Issue disjoint forecasts without refitting or using source errors."""
    plan = source._plan
    if windows < 2:
        raise ValueError("Transfer calibration requires at least two windows")
    if step < plan.horizon:
        raise ValueError("step must be at least the maximum calibration lead")
    rows = polars_input.read(
        history,
        plan.fields,
        plan.freq,
        allow_missing=bool(plan.known_by_horizon),
    )
    _polars_recalibrate.observed(rows, "Transfer requires complete history")
    if not source._reserved.isdisjoint(rows["unique_id"].unique()):
        raise ValueError("Transfer requires new series IDs")
    panel = polars_input.align(rows, plan.freq, plan.horizon)
    ticks = panel.dates.cast(_library("polars").Int64)
    last = panel.count - plan.horizon
    first = last - (windows - 1) * step
    if first <= 0:
        raise ValueError("Too few timestamps for windows, step and horizon")
    _polars_calendar.check_transfer(
        cutoff, ticks[first], plan.freq, ticks[1] - ticks[0]
    )
    forecasts = []
    # Frozen target scales belong to the new series. Fit them at the first
    # issuance and reuse them for every window and subsequent live updates.
    stats = None
    for origin in range(first, last + 1, step):
        current = polars_state.state(plan, panel, origin, stats=stats)
        model = dataclasses.replace(
            source, _state=current, _first=current.instant, _fitted=None
        )
        forecasts.append(model.predict())
        stats = model.frozen_scale
    final = polars_state.state(plan, panel, panel.count, stats=stats)
    deployed = dataclasses.replace(
        source, _state=final, _first=final.instant, _fitted=None
    )
    return released(panel, forecasts), deployed


def _limits(
    groups: pl.DataFrame,
    counts: pl.DataFrame,
    level: float,
    signed: bool,
) -> pl.DataFrame:
    """Gather one pair of limits per series, model and lead."""
    engine = _library("polars")
    fraction = Fraction(str(level))
    name = "signed_error" if signed else "absolute_error"
    pairs = [
        polars_scores.ranks(n, fraction, signed)
        for n in counts["n_calibration"]
    ]
    ranks = counts.with_columns(
        engine.Series("lo", [p[0] for p in pairs], dtype=engine.Int64),
        engine.Series("hi", [p[1] for p in pairs], dtype=engine.Int64),
    )
    scores = engine.col(name).list
    return groups.join(ranks, on="n_calibration").select(
        *_KEYS,
        "n_calibration",
        lo=scores.get(engine.col("lo"), null_on_oob=True),
        hi=scores.get(engine.col("hi"), null_on_oob=True),
    )


def intervals(
    predictions: pl.DataFrame,
    errors: pl.DataFrame,
    level: polars_scores.Coverage,
) -> pl.DataFrame:
    """Sort calibration scores once, preserving missing leads at each level."""
    engine = _library("polars")
    signed = "signed_error" in errors.columns
    name = "signed_error" if signed else "absolute_error"
    groups = errors.group_by(_KEYS).agg(
        engine.col(name).sort(),
        engine.len().cast(engine.Int64).alias("n_calibration"),
    )
    counts = groups.select("n_calibration").unique()
    if isinstance(level, tuple):
        limits = engine.concat(
            [
                _limits(groups, counts, target, signed).with_columns(
                    level=engine.lit(target)
                )
                for target in level
            ]
        )
        keys = [*_KEYS, "level"]
        predictions = polars_scores.expand(predictions, level)
    else:
        limits = _limits(groups, counts, level, signed)
        keys = _KEYS
    point = engine.col("prediction")
    lower = engine.col("lo")
    result = (
        predictions.join(limits, on=keys, how="left", maintain_order="left")
        .with_columns(
            lower=point + lower if signed else point - lower,
            upper=point + engine.col("hi"),
            n_calibration=engine.col("n_calibration").fill_null(0),
        )
        .drop("lo", "hi")
    )
    if any(result[name].is_infinite().any() for name in ("lower", "upper")):
        raise ValueError("Forecast intervals exceed float64 range")
    return result
