# SPDX-License-Identifier: SUL-1.0
"""In-sample diagnostics for native Polars regression batches."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from falak_ml import _arrays
from falak_ml.forecast import _polars_steps
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl

    from falak_ml.forecast import polars_state, polars_targets

_PATH = ("model", "unique_id", "origin")


def collect(
    train: pl.DataFrame,
    lead: int,
    model: str,
    prediction: np.ndarray,
    *,
    stacked: bool,
) -> pl.DataFrame:
    """Keep fitted predictions aligned with the exact batch used in fit."""
    engine = _library("polars")
    values = _arrays.numeric(prediction, (train.height,), "prediction")
    horizon = (
        engine.col("horizon") if stacked else engine.lit(lead, engine.Int64)
    )
    return train.select(
        "unique_id",
        origin=engine.col("ds"),
        issued=engine.col("step"),
        step=engine.col("step") + (horizon - 1),
        horizon=horizon,
        model=engine.lit(model),
        prediction=engine.Series(values),
    )


def _anchors(
    history: pl.DataFrame,
    plan: polars_state.Plan,
    inverse: polars_targets.Inverse | None,
) -> pl.DataFrame:
    """Compute the previous observation at each layer before differencing."""
    engine = _library("polars")
    y = engine.col("y")
    frame = history.select("unique_id", "step", "ds", "y", "release")
    frame = frame.with_columns(actual=y)
    if plan.targets.differences:
        frame, _ = plan.targets.prepare(
            frame, frame["step"].max() + 1, inverse.stats, diagnostics=True
        )
    return frame.drop("y", "release")


def _complete(rows: pl.DataFrame, lags: tuple[int, ...]) -> pl.DataFrame:
    """Exclude incomplete paths or unreleased anchors."""
    engine = _library("polars")
    horizon = engine.col("horizon")
    # A missing training row (e.g. an unreleased plan) truncates that path.
    complete = horizon.cum_count().over(_PATH) == horizon
    for i, lag in enumerate(lags):
        published = engine.col(f"release_{i}") <= engine.col("issued")
        complete &= (horizon > lag) | published.fill_null(False)
    # Older Polars versions require separate stages for window expressions.
    rows = rows.with_columns(complete=complete.cast(engine.Int8))
    return rows.filter(engine.col("complete").cum_min().over(_PATH) == 1)


def _integrate(rows: pl.DataFrame, index: int, lag: int) -> pl.DataFrame:
    """Invert one difference without using intervening observations."""
    engine = _library("polars")
    horizon = engine.col("horizon")
    anchor = (
        engine.when(horizon <= lag)
        .then(engine.col(f"value_{index}"))
        .otherwise(0.0)
    )
    return rows.with_columns(
        prediction=(engine.col("prediction") + anchor)
        .cum_sum()
        .over(*_PATH, horizon % lag)
    )


def restore(
    batches: list[pl.DataFrame],
    history: pl.DataFrame,
    plan: polars_state.Plan,
    inverse: polars_targets.Inverse | None,
) -> pl.DataFrame:
    """Return original-scale fitted values and matching observed targets."""
    engine = _library("polars")
    rows = engine.concat(batches).join(
        _anchors(history, plan, inverse),
        on=["unique_id", "step"],
        validate="m:1",
    )
    if inverse is not None:
        rows = rows.join(inverse.stats, on="unique_id", validate="m:1")
    rows = rows.sort(*_PATH, "horizon")
    lags = plan.targets.differences
    if lags:
        rows = _complete(rows, lags)
    index = len(lags)
    with np.errstate(over="ignore", invalid="ignore"):
        for stage in reversed(plan.targets.steps):
            if stage == "difference":
                index -= 1
                rows = _integrate(rows, index, lags[index])
            else:
                values = _polars_steps.undo(
                    stage,
                    rows["prediction"].to_numpy(),
                    rows,
                    plan.targets.global_transformer,
                )
                rows = rows.with_columns(prediction=engine.Series(values))
    if lags and plan.strategy != "recursive":
        rows = rows.filter(engine.col("horizon").is_in(plan.leads))
    values = rows["prediction"].to_numpy()
    if not np.isfinite(values).all():
        raise ValueError("Fitted predictions exceed numeric range")
    return rows.select(
        "unique_id",
        "ds",
        "origin",
        "horizon",
        "model",
        "actual",
        prediction=engine.Series(values),
    )
