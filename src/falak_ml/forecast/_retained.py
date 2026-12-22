# SPDX-License-Identifier: SUL-1.0
"""Bound the inference state of a fully trained regression."""

import dataclasses

import pandas as pd

from falak_ml.forecast import _global_design as design
from falak_ml.forecast import _validation


def count(keep_last_n: int | None, width: int) -> int | None:
    """Check that appending one new value can rebuild a complete window."""
    if keep_last_n is None:
        return None
    keep = _validation.positive(keep_last_n, "keep_last_n")
    minimum = max(1, width - 1)
    if keep < minimum:
        raise ValueError(
            f"keep_last_n must be at least {minimum} for feature width {width}"
        )
    return keep


def limit(context: design.Context, keep: int | None) -> design.Context:
    """Copy the retained slice so it does not hold the full array alive."""
    if keep is None or keep >= context.tail.shape[1]:
        return context
    return dataclasses.replace(context, tail=context.tail[:, -keep:].copy())


def diagnostics(
    frame: pd.DataFrame | None, keep: int | None
) -> pd.DataFrame | None:
    """Keep every fitted lead for the latest distinct target dates per ID."""
    if frame is None or keep is None or keep >= len(frame):
        return frame
    ranks = frame.groupby("unique_id")["ds"].rank(
        method="dense", ascending=False
    )
    return frame.loc[ranks <= keep].reset_index(drop=True)
