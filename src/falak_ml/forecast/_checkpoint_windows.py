# SPDX-License-Identifier: SUL-1.0
"""Checks publication times at each candidate checkpoint training origin."""

import numpy as np
import pandas as pd


def eligible(
    history: pd.DataFrame,
    future: pd.DataFrame,
    *,
    known: bool,
    joint: bool = False,
) -> np.ndarray | None:
    """Marks allowed cuts after each prefix, or returns None for no filtering.

    Column k represents a context ending just before target k. At the
    corresponding forecast origin the label delay has already elapsed, so
    labels through k - 1 and features through the final prediction must have
    been published strictly before that date. Joint queries need every
    channel to pass at the same cut.
    """
    if not known and "forecast_releases" not in history.attrs:
        return None
    if known and "forecast_known_at" not in history.attrs:
        raise ValueError("Fine-tuning with known features requires known_at.")
    dates = pd.DatetimeIndex(history["ds"].unique()).sort_values()
    requested = pd.DatetimeIndex(future["ds"].unique()).sort_values()
    origin = future.attrs.get("forecast_origin", requested[0])
    gap = requested.get_loc(origin)
    count = len(dates) - len(requested)
    if count < 1:
        # The trainer reports its own minimum history requirement.
        return None
    order = (
        history.reset_index(drop=True).sort_values(["unique_id", "ds"]).index
    )
    starts = dates[gap + 1 : gap + count + 1].to_numpy(dtype="datetime64[ns]")

    def latest(attr: str) -> np.ndarray:
        stamps = pd.DatetimeIndex(history.attrs[attr])
        if len(stamps) != len(history) or stamps.hasnans:
            raise ValueError(f"Invalid publication timestamps in {attr}.")
        matrix = stamps.to_numpy(dtype="datetime64[ns]")[order]
        return np.maximum.accumulate(matrix.reshape(-1, len(dates)), axis=1)

    mask = np.ones((len(history) // len(dates), count + 1), dtype=bool)
    mask[:, 0] = False
    if "forecast_releases" in history.attrs:
        mask[:, 1:] &= latest("forecast_releases")[:, :count] < starts
    if known:
        mask[:, 1:] &= latest("forecast_known_at")[:, -count:] < starts
    if joint:
        mask = mask.all(axis=0, keepdims=True)
    if not mask.any(axis=1).all():
        raise ValueError(
            "No eligible training windows. Check available_at and known_at "
            "against the historical forecast origins."
        )
    return None if mask[:, 1:].all() else mask
