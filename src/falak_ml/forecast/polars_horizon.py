# SPDX-License-Identifier: SUL-1.0
"""Select prediction leads without changing a fitted Polars model."""

from __future__ import annotations

from collections import abc
import dataclasses
from typing import TYPE_CHECKING

from falak_ml.forecast import (
    _polars_errors,
    polars_input,
    polars_options,
    polars_state,
)
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl

Horizon = int | abc.Sequence[int] | None
_KEYS = ["unique_id", "ds"]


def selected_leads(
    plan: polars_state.Plan, horizon: int | abc.Sequence[int]
) -> abc.Sequence[int]:
    """Cap direct forecasts at trained leads and allow recursive extension."""
    if plan.strategy == "recursive":
        return polars_options.normalize_leads(horizon)
    return retained_leads(plan.leads, horizon)


def retained_leads(
    available: abc.Sequence[int], horizon: int | abc.Sequence[int]
) -> abc.Sequence[int]:
    """Select a prefix or an exact subset of existing forecast leads."""
    leads = polars_options.normalize_leads(horizon)
    if not available or leads[-1] > available[-1]:
        raise ValueError("Requested horizon exceeds the fitted horizon")
    if isinstance(leads, range):
        if len(available) == available[-1]:
            return leads
        selected = tuple(lead for lead in available if lead <= leads[-1])
        if not selected:
            raise ValueError("No fitted leads within the requested horizon")
        return selected
    allowed = available if isinstance(available, range) else set(available)
    if any(lead not in allowed for lead in leads):
        raise ValueError(
            "Request only fitted leads for direct or stacked models"
        )
    return leads


def _extend(plan: polars_state.Plan, state: polars_state.State) -> pl.DataFrame:
    """Build a longer grid from the exact original issuance timestamp."""
    engine = _library("polars")
    first = state.grid["origin"].head(1).alias("ds")
    dates = polars_input.calendar(first, 0, plan.horizon, plan.freq)
    periods = dates.to_frame().with_columns(
        origin=engine.col("ds").first(),
        horizon=engine.int_range(1, plan.horizon + 1),
    )
    return (
        state.features.select("unique_id")
        .join(periods, how="cross")
        .sort(_KEYS)
    )


def select(
    plan: polars_state.Plan, state: polars_state.State, horizon: Horizon
) -> tuple[polars_state.Plan, polars_state.State]:
    """Return a one-call view, retaining any necessary intermediate rows."""
    if horizon is None:
        return plan, state
    selected = dataclasses.replace(plan, leads=selected_leads(plan, horizon))
    if selected.horizon > plan.horizon:
        grid = _extend(selected, state)
        future = None
    else:
        grid = state.grid.filter(state.grid["horizon"] <= selected.horizon)
        future = state.future
        if future is not None:
            future = future.join(
                selected.required(grid), on=_KEYS, how="semi"
            ).sort(_KEYS)
    return selected, dataclasses.replace(state, grid=grid, future=future)


def missing(
    required: pl.DataFrame, future: polars_input.Source, freq: str | int
) -> pl.DataFrame:
    """Find missing dates while rejecting duplicate future rows."""
    present = polars_input.read(
        future, polars_input.Columns(), freq, future=True, empty=True
    ).select(_KEYS)
    if present.is_duplicated().any():
        raise ValueError(
            "Duplicate future keys. More than one row for "
            f"{_polars_errors.repeated(present)}"
        )
    return required.join(present, on=_KEYS, how="anti").sort(_KEYS)
