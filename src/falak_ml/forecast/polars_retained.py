# SPDX-License-Identifier: SUL-1.0
"""Lossless post-fit tail limits for native Polars regressions."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from falak_ml.forecast import _validation
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl

    from falak_ml.forecast import polars_input, polars_state


def validate(plan: polars_state.Plan, keep: int | None) -> int | None:
    """Require enough raw history to reconstruct every fitted feature."""
    if keep is None:
        return None
    keep = _validation.positive(keep, "keep_last_n")
    if keep >= 2**63:
        raise ValueError("keep_last_n must fit a signed 64-bit integer")
    if plan.max_history is not None and plan.max_history <= keep:
        return keep
    if (plan.targets.scale or plan.targets.boxcox) and not plan.freeze_scale:
        raise ValueError(
            "For adaptive scaling use freeze_scale=True or "
            "max_history <= keep_last_n"
        )
    if plan.lags.width is None:
        raise ValueError("Unbounded lags require max_history <= keep_last_n")
    minimum = plan.lags.width + sum(plan.targets.differences)
    if keep < minimum:
        raise ValueError(
            f"keep_last_n must be at least {minimum} for lags and differences"
        )
    return keep


def width(plan: polars_state.Plan, keep: int | None) -> int | None:
    """Combine the fit-time restriction and the post-fit limit."""
    if keep is None:
        return plan.width
    if plan.width is None:
        return keep
    return min(keep, plan.width)


def history(
    plan: polars_state.Plan, panel: polars_input.Panel, origin: int
) -> pl.DataFrame:
    """Trim all series before lag computation and preserve absolute steps."""
    start = 0 if plan.max_history is None else max(0, origin - plan.max_history)
    frame = panel.frame
    if not start and origin == panel.count and not frame["y"].null_count():
        return frame
    step = _library("polars").col("step")
    return frame.filter((step >= start) & (step < origin))


def limit(
    plan: polars_state.Plan, state: polars_state.State, keep: int | None
) -> polars_state.State:
    """Keep the training tick numbering for recursive predictions."""
    if keep is None or keep >= state.origin:
        return state
    first = state.origin - keep
    normalized = state.normalized
    if normalized is not None:
        # The leading observations seed the first usable difference.
        start = first + sum(plan.targets.differences)
        normalized = normalized.filter(normalized["step"] >= start)
    return dataclasses.replace(
        state,
        history=state.history.filter(state.history["step"] >= first),
        normalized=normalized,
    )


def diagnostics(
    frame: pl.DataFrame | None, keep: int | None
) -> pl.DataFrame | None:
    """Preserve all model and lead predictions for the last target dates."""
    if frame is None or keep is None or keep >= frame.height:
        return frame
    dates = _library("polars").col("ds")
    return frame.filter(
        dates.rank(method="dense", descending=True).over("unique_id") <= keep
    )
