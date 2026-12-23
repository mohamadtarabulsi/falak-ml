# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Nixtla MLForecast 1.1.0, Apache License 2.0.
# Source: mlforecast/forecast.py (_compute_recursive_fitted_values_on_demand).
# Modified for batched Polars origins and fixed feature availability.
"""Replay recursive predictions at historical training origins in Polars."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from falak_ml.forecast import _forest_steps, _polars_tail
from falak_ml.forecast import polars_diagnostics
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl

    from falak_ml.forecast import polars_design, polars_fitted, polars_state


def extend(
    design: polars_design.Design,
    state: polars_state.State,
    history: pl.DataFrame,
    train: pl.DataFrame,
    model: polars_fitted.PolarsFitted,
    steps: int,
) -> list[pl.DataFrame]:
    """Replay eligible rows with feedback at a fixed origin."""
    engine = _library("polars")
    available = {
        block["step"][0]: block.sort("unique_id")
        for block in train.partition_by("step", maintain_order=True)
    }
    steps = min(steps, len(available))
    plan = dataclasses.replace(design.plan, leads=range(1, steps + 1))
    source = history if state.normalized is None else state.normalized
    source = source.select(*plan.history, "step", "release")
    pooled = any(not p.local for p in plan.lags.pools)
    forecasts = []
    for name, trained in model.estimators.items():
        for origin, initial in available.items():
            issued = rows = initial
            past = source.filter(engine.col("step") < origin)
            for lead in range(1, steps + 1):
                step = origin + lead - 1
                matrix = rows.select(model.feature_names).to_numpy().copy()
                diag = polars_diagnostics.collect(
                    issued,
                    lead,
                    name,
                    _forest_steps.predict(trained[1], matrix),
                    stacked=False,
                )
                forecasts.append(diag)
                if lead == steps or step + 1 not in available:
                    break
                if pooled and rows.height != state.features.height:
                    break
                past = past.join(
                    rows.select("unique_id"), on="unique_id", how="semi"
                )
                # Use the same release-aware feedback as deployment.
                past, features = _polars_tail.feedback(
                    plan,
                    past,
                    origin,
                    step,
                    rows.with_columns(diag["prediction"]),
                    partial=True,
                )
                future = available[step + 1]
                if plan.fields.known:
                    future = future.filter(
                        engine.col("known_at").cast(engine.Int64)
                        < issued["ds"].cast(engine.Int64)[0]
                    )
                keys = future.select(
                    "unique_id",
                    "ds",
                    *plan.fields.known,
                    *plan.dates.names,
                    *(["known_at"] if plan.lags.partitions else []),
                )
                rows = features.join(keys, on="unique_id").sort("unique_id")
                if plan.lags.partitions and rows.height:
                    rows = plan.lags.match(
                        past,
                        rows,
                        step + 1,
                        issue=issued["ds"].cast(engine.Int64)[0],
                        partial=True,
                    ).drop_nulls(model.feature_names)
                if rows.is_empty() or (
                    pooled and rows.height != state.features.height
                ):
                    break
                issued = issued.join(
                    rows.select("unique_id"), on="unique_id", how="semi"
                ).sort("unique_id")
    return forecasts
