# SPDX-License-Identifier: SUL-1.0
"""Finds the historical windows that a checkpoint fit may learn from."""

import dataclasses
import warnings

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
    codes, ids = pd.factorize(history["unique_id"], sort=True)
    places = dates.get_indexer(history["ds"])
    starts = dates[gap + 1 : gap + count + 1].to_numpy(dtype="datetime64[ns]")

    def latest(attr: str) -> np.ndarray:
        stamps = pd.DatetimeIndex(history.attrs[attr])
        if len(stamps) != len(history) or stamps.hasnans:
            raise ValueError(f"Invalid publication timestamps in {attr}.")
        # Dates before a series starts can never be late.
        matrix = np.full((len(ids), len(dates)), dates[0].to_datetime64())
        matrix[codes, places] = stamps.to_numpy(dtype="datetime64[ns]")
        return np.maximum.accumulate(matrix, axis=1)

    mask = np.ones((len(ids), count + 1), dtype=bool)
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


def contexts(
    targets: np.ndarray, horizon: int, mask: np.ndarray | None, joint: bool
) -> np.ndarray:
    """Counts the observed targets in a row before each cut.

    Args:
        targets: One row per series, with NaN where no target was observed.
        horizon: Number of labels from each cut on.
        mask: Allowed cuts from eligible, or None to allow all of them.
        joint: Whether one window holds the same dates of all series.

    Returns:
        One row per series and one column per cut. Zero marks a cut without
        an observed label at every lead. Joint windows have a single row.
    """
    steps = np.arange(1, targets.shape[1] + 1, dtype=np.int32)
    gaps = np.where(np.isfinite(targets), 0, steps)
    runs = steps - np.maximum.accumulate(gaps, axis=1)
    lengths = np.maximum(runs[:, horizon - 1 :] - horizon, 0)
    if mask is not None:
        lengths = np.where(mask, lengths, 0)
    return lengths.min(axis=0, keepdims=True) if joint else lengths


@dataclasses.dataclass(frozen=True)
class Group:
    """Series that learn from the same number of past observations.

    Attributes:
        length: Context length of every window.
        rows: Positions of the series.
        usable: Which cuts leave that much context, for each series.
    """

    length: int
    rows: np.ndarray
    usable: np.ndarray

    def draw(
        self, rng: np.random.Generator, size: int, joint: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        """Picks series at random, then one window of each."""
        picks = np.zeros(size, dtype=int)
        if not joint:
            picks = rng.integers(len(self.rows), size=size)
        order = rng.integers(self.usable[picks].sum(axis=1))
        cuts = [
            np.flatnonzero(self.usable[pick])[index]
            for pick, index in zip(picks, order)
        ]
        return self.rows[picks], np.asarray(cuts) - self.length


def groups(lengths: np.ndarray, limit: int, minimum: int) -> list[Group]:
    """Gives each series a context of over half of the history it can use.

    A single length would either leave out series with a short history or
    cut the history of all others. A series that never has the minimum
    context is in no group.
    """
    longest = np.minimum(lengths.max(axis=1, initial=0), limit)
    left = np.flatnonzero(longest >= minimum)
    found = []
    while len(left):
        near = longest[left] * 2 > longest[left].max()
        rows = left[near]
        length = int(longest[rows].min())
        found.append(Group(length, rows, lengths[rows] >= length))
        left = left[~near]
    return found


def report_unused(ids: list[str], used: np.ndarray, reason: str) -> None:
    """Warns about series that cannot train the model and names a few."""
    unused = sorted(set(range(len(ids))) - set(used.tolist()))
    if unused:
        names = ", ".join(ids[row] for row in unused[:5])
        warnings.warn(
            f"{len(unused)} of {len(ids)} series have {reason} and do not "
            f"train the model. First series: {names}.",
            UserWarning,
            stacklevel=2,
        )
