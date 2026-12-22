# SPDX-License-Identifier: SUL-1.0
"""In-sample diagnostics for native Polars regression batches."""

from __future__ import annotations

from collections import abc
from typing import TYPE_CHECKING
import warnings

import numpy as np

from falak_ml import _arrays
from falak_ml.forecast import _callers, _polars_steps
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl

    from falak_ml.forecast import (
        _polars_batches,
        polars_input,
        polars_state,
        polars_targets,
    )

_PATH = ("model", "unique_id", "origin")
_NAMED = 5


def watch(
    batches: _polars_batches.Rows,
    state: polars_state.State,
    panel: polars_input.Panel,
) -> _polars_batches.Rows:
    """Pass batches on. After the final fit, name the series without rows."""
    ids = state.features.select("unique_id")
    # Folds of a validation start with little history. They stay silent.
    absent = ids if state.origin == panel.count else ids.clear()
    for lead, rows in batches:
        if absent.height:
            shown = getattr(rows, "ids", None)
            if shown is None:
                shown = rows["unique_id"]
            absent = absent.join(shown.to_frame(), on="unique_id", how="anti")
            del shown
        # Keep no reference, so that training can free the table.
        batch = [rows]
        del rows
        yield lead, batch.pop()
    count = absent.height
    if not count:
        return
    first = absent["unique_id"].sort().head(_NAMED)
    names = ", ".join(map(repr, first))
    if count > _NAMED:
        names += f" and {count - _NAMED} more"
    warnings.warn(
        f"{count} of {ids.height} series gave no training rows: {names}. "
        "Their history is too short for the lags, windows and differences, "
        "or their values were published too late. The models forecast them "
        "with what they learned from the other series. Use shorter lags and "
        "windows to train on them too.",
        stacklevel=_callers.depth(),
    )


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
    index = np.arange(rows.height)
    changed = rows.select(
        engine.any_horizontal(
            engine.col(name).ne_missing(engine.col(name).shift())
            for name in _PATH
        )
    )
    start = np.maximum.accumulate(
        np.where(changed.to_series().to_numpy() | (index == 0), index, 0)
    )
    horizon = rows["horizon"].to_numpy()
    # A missing training row (e.g. an unreleased plan) truncates that path.
    complete = index - start + 1 == horizon
    for i, lag in enumerate(lags):
        published = rows[f"release_{i}"] <= rows["issued"]
        complete &= (horizon > lag) | published.fill_null(False).to_numpy()
    # The first incomplete row of a path also excludes all rows after it.
    missed = np.maximum.accumulate(np.where(complete, -1, index))
    return rows.filter(engine.Series(missed < start))


def _integrate(rows: pl.DataFrame, index: int, lag: int) -> pl.DataFrame:
    """Invert one difference without using intervening observations."""
    horizon = rows["horizon"].to_numpy()
    anchor = np.where(horizon <= lag, rows[f"value_{index}"].to_numpy(), 0.0)
    values = rows["prediction"].to_numpy() + anchor
    # Complete paths are sorted, so an earlier step is that many rows before.
    for step in range(lag + 1, max(horizon, default=0) + 1):
        later = np.flatnonzero(horizon == step)
        values[later] = values[later - lag] + values[later]
    return rows.with_columns(prediction=_library("polars").Series(values))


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
