# SPDX-License-Identifier: SUL-1.0
"""Replay disjoint windows of new observations with deployed estimators."""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

from falak_ml.forecast import _polars_labels, _validation, polars_input
from falak_ml.forecast.data import _library
from falak_ml.forecast.polars_cv import released

if TYPE_CHECKING:
    import polars as pl

    from falak_ml.forecast.polars_fitted import PolarsFitted
    from falak_ml.forecast.polars_partial import IncrementalPolars

# pylint: disable=protected-access


def observed(rows: pl.DataFrame, task: str) -> None:
    """Requires an outcome in every row that is used to judge forecasts."""
    missing = rows.filter(rows["y"].is_null())
    if missing.height:
        raise ValueError(
            f"{task}. y is missing for {_polars_labels.place(missing)}. "
            "Fill in the value, or pass a plan to predict instead"
        )


def _check_starts(rows: pl.DataFrame, origins: pl.DataFrame) -> None:
    """Requires new rows that continue the history of every series."""
    engine = _library("polars")
    starts = rows.group_by("unique_id").agg(ds=engine.col("ds").min())
    both = origins.join(starts, on="unique_id", how="full", coalesce=True)
    wrong = both.filter(~engine.col("origin").eq_missing(engine.col("ds")))
    if wrong.is_empty():
        return
    name, origin, start = wrong.sort("unique_id").row(0)
    if origin is None:
        problem = "is a new series"
    elif start is None:
        problem = "has no rows"
    else:
        origin, start = map(_polars_labels.date, (origin, start))
        problem = f"starts on {start} but its origin is {origin}"
    raise ValueError(
        "Supply every series beginning at its current origin. "
        f"{name} {problem}"
    )


def replay(
    active: IncrementalPolars,
    new_data: polars_input.Source,
    windows: int,
    step: int,
) -> tuple[pl.DataFrame, PolarsFitted, int, int]:
    """Issue forecasts before ingesting their labels and leave active intact."""
    plan = active._states[0]._plan
    engine = _library("polars")
    count = _validation.positive(windows, "windows")
    stride = _validation.positive(step, "step")
    if stride < plan.horizon:
        raise ValueError("step must be at least the maximum calibration lead")
    rows = polars_input.read(
        new_data,
        plan.fields,
        plan.freq,
        allow_missing=bool(plan.known_by_horizon),
    )
    observed(rows, "Recalibration requires complete observations")
    _check_starts(rows, active.origins)
    panel = polars_input.align(rows, plan.freq, plan.horizon)
    first = panel.count - plan.horizon - (count - 1) * stride
    ticks = engine.col("step")
    latest = panel.frame.group_by("unique_id").agg(ticks.min())["step"].max()
    if first < latest:
        raise ValueError("Too few timestamps for windows, step and horizon")

    # Partial updates replace state partitions atomically. Catch up lagging
    # series on a separate cursor before issuing the first common forecast.
    staged = copy.copy(active)
    prefix = panel.frame.filter(ticks < first)
    if prefix.height:
        staged.update(prefix)
    model = staged.snapshot()
    forecasts = []
    batches = (
        panel.frame.filter(ticks >= first)
        .with_columns(step=(ticks - first) // stride)
        .partition_by("step", maintain_order=True)
    )
    for batch in batches:
        future = None
        if plan.fields.known:
            future = batch.join(
                model.make_future_dataframe(),
                on=["unique_id", "ds"],
                how="semi",
            )
        forecasts.append(model.predict(future))
        model.update(batch)
    return released(panel, forecasts), model, count, stride
