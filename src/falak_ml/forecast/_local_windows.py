# SPDX-License-Identifier: SUL-1.0
"""Nested validation on a dense panel with per-row publication times."""

import numpy as np
import pandas as pd


def folds(
    history,
    panel,
    *,
    model: str,
    minimum: int,
    width: int,
    windows: int = 1,
    stride: int | None = None,
):
    """Finds released prefixes and validates covariates at inner origins."""
    size = panel.targets.shape[1]
    stride = stride or width
    first = size - width - (windows - 1) * stride
    if first < minimum or width == 0:
        raise ValueError(f"Insufficient history for {model} validation windows")
    ordered = history.reset_index(drop=True).sort_values(["unique_id", "ds"])
    dates = pd.DatetimeIndex(ordered["ds"].iloc[:size])
    releases = (
        pd.DatetimeIndex(ordered["ds"])
        if panel.releases is None
        else panel.releases.take(ordered.index)
    )
    known = None
    if panel.known.shape[2]:
        if panel.known_at is None:
            raise ValueError(
                f"{model} selection requires known_at metadata. "
                "Use known_at in the input data, or set "
                "history.attrs['forecast_known_at'] on direct calls."
            )
        known = panel.known_at.take(ordered.index)
    for start in range(0, len(history), size):
        released = releases[start : start + size]
        splits = []
        for validation in range(first, size - width + 1, stride):
            origin = dates[validation]
            stop = validation + width
            incomplete = np.flatnonzero(released[:validation] >= origin)
            cut = int(incomplete[0]) if len(incomplete) else validation
            if cut < minimum:
                raise ValueError(
                    f"Too few released observations for {model} validation"
                )
            if (
                known is not None
                and (known[start : start + stop] >= origin).any()
            ):
                raise ValueError(
                    f"Covariate unavailable at an inner {model} origin"
                )
            splits.append((cut, validation, stop))
        yield splits
