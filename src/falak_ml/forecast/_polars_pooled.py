# SPDX-License-Identifier: SUL-1.0
"""Compute lag windows over raw observations sharing a group and date."""

from __future__ import annotations

from typing import TYPE_CHECKING

from falak_ml.forecast import lag_plan
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl

_KEYS = ["unique_id", "step"]


def _window(spec: lag_plan.Window, age: int, size: int) -> pl.Expr:
    """Count dates for window length and individual rows for min_samples."""
    engine = _library("polars")
    if age >= size:
        return engine.lit(None, engine.Float64)
    step = engine.col("step")
    keys = [engine.col("unique_id")]
    if spec.period > 1:
        keys.append(step % min(size, spec.period))
    span = size
    if spec.width is not None:
        span = min(size, 1 + (spec.width - 1) * spec.period)
    duration = f"{span}i"
    release = engine.col("release").fill_null(2**63 - 1)
    ready = release.rolling_max_by("step", window_size=duration) <= step + age
    # Exclude inaccessible values from the running arithmetic even when
    # their magnitude could affect subsequent, fully published windows.
    source = (
        engine.when(release <= step + age + span - 1)
        .then(engine.col("y"))
        .otherwise(0.0)
        .fill_null(0.0)
    )
    if spec.statistic.startswith("q"):
        score = source.rolling_quantile_by(
            "step",
            quantile=float(spec.statistic[1:]),
            interpolation="linear",
            window_size=duration,
            min_samples=spec.minimum,
        )
    else:
        score = getattr(source, f"rolling_{spec.statistic}_by")(
            "step", window_size=duration, min_samples=spec.minimum
        )
    return engine.when(ready).then(score).over(keys)


def features(
    members: pl.DataFrame, plan: lag_plan.Plan, size: int
) -> pl.DataFrame:
    """Shift once per timestamp, then restore each member's row order."""
    engine = _library("polars")
    windows = []
    shifts = []
    for spec, requests in plan.windows.items():
        for name, age in requests.items():
            windows.append(_window(spec, age, size).alias(name))
            shifts.append(
                engine.col(name).shift(min(age, size)).over("unique_id")
            )
    # Each rolling_by window has the same right endpoint for all rows on
    # that date. Collapse duplicates only after the statistics are computed.
    pooled = (
        members.sort(_KEYS, maintain_order=True)
        .select(*_KEYS, *windows)
        .unique(_KEYS, maintain_order=True)
        .with_columns(shifts)
    )
    values = (
        members.select(_KEYS)
        .join(pooled, on=_KEYS, how="left", maintain_order="left")
        .drop(_KEYS)
    )
    if plan.operations:
        columns = {name: values[name].to_numpy() for name in values.columns}
        plan.finish(columns)
        values = engine.DataFrame(columns, nan_to_null=True)
    return values.select(plan.outputs)
