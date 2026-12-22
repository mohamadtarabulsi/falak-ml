# SPDX-License-Identifier: SUL-1.0
"""Draw demand over several days from complete past forecast errors.

Errors of neighboring days belong together: a week that starts high tends to
stay high. Each path therefore adds one whole vector of past errors to the
forecast and never mixes days of different vectors.
"""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast._scaled_errors import _sizes

# Past forecasts needed to say anything about their errors.
FEWEST = 8


def _expected_size(level: np.ndarray, size: np.ndarray) -> np.ndarray:
    """Returns the error size that is usual at each sales level.

    Errors of sales follow a power of the level (Taylor's law), so a straight
    line through the logarithms describes all items at once.
    """
    known = (level > 0) & (size > 0)
    if not known.any():
        return np.full(len(level), 1.0)
    x, y = np.log(level[known]), np.log(size[known])
    slope = 0.0
    if known.sum() > 2 and np.ptp(x) > 0:
        slope = np.clip(np.polyfit(x, y, 1)[0], 0.0, 1.0)
    shift = np.mean(y - slope * x)
    return np.exp(shift + slope * np.log(np.maximum(level, level[known].min())))


@dataclasses.dataclass(frozen=True, eq=False)
class Errors:
    """Past error vectors, sorted by the sales level of their item.

    Attributes:
        vectors: Actual minus forecast, one row per item and forecast date,
            in units of the error size that was usual for the item.
        place: Position in vectors of the middle of each item's rows.
        size: Error size to expect next for each item.
        whole: Whether sales come in whole units.
    """

    vectors: np.ndarray
    place: np.ndarray
    size: np.ndarray
    whole: bool

    @classmethod
    def read(
        cls, rows: pd.DataFrame, ids: pd.Index, point: np.ndarray
    ) -> "Errors":
        """Arranges past forecasts with known outcomes.

        Args:
            rows: Forecasts of one model with their outcomes. A blank outcome
                gets the average error of its window.
            ids: Items to plan.
            point: Current forecast per item and period.

        Returns:
            The scaled errors of all items.

        Raises:
            ValueError: If fewer than eight past forecasts are known.
        """
        horizon = point.shape[1]
        rows = rows[rows["unique_id"].isin(ids)]
        window, origins = pd.factorize(rows["origin"], sort=True)
        errors = np.full((len(ids), len(origins), horizon), np.nan)
        actual = rows["actual"].to_numpy(dtype=float)
        errors[
            ids.get_indexer(rows["unique_id"]),
            window,
            rows["horizon"].to_numpy() - 1,
        ] = actual - rows["prediction"].to_numpy(dtype=float)
        known = np.isfinite(errors)
        usable = known.mean(axis=2) >= 0.5
        if usable.sum() < FEWEST:
            raise ValueError(
                f"Only {int(usable.sum())} past forecasts show how far off a "
                f"forecast of {horizon} periods can be, and {FEWEST} are "
                "needed. Use a longer history or more calibration_windows"
            )
        count = np.maximum(known.sum(axis=2), 1)
        average = np.where(known, errors, 0).sum(axis=2) / count
        errors = np.where(known, errors, average[:, :, None])
        ends = rows.groupby(window)["ds"].max().to_numpy()
        later = np.asarray(origins)[None, :] > ends[:, None]
        level = point.mean(axis=1)
        size = np.where(usable, np.abs(errors).mean(axis=2), np.nan)
        own = np.nansum(size, axis=1) / np.maximum(usable.sum(axis=1), 1)
        base = _expected_size(level, own)
        ahead, past = _sizes(size, base, later | later.T)
        return cls._sorted(
            errors / past[:, :, None],
            usable,
            level,
            ahead,
            bool((actual[np.isfinite(actual)] % 1 == 0).all()),
        )

    @classmethod
    def _sorted(cls, scaled, usable, level, ahead, whole) -> "Errors":
        """Puts items with similar sales next to each other."""
        order = np.argsort(level, kind="stable")
        kept = usable[order]
        count = kept.sum(axis=1)
        middle = np.cumsum(count) - (count + 1) // 2
        place = np.empty(len(order), dtype=int)
        place[order] = np.maximum(middle, 0)
        return cls(scaled[order][kept], place, ahead, whole)

    def pick(self, count: int) -> np.ndarray:
        """Returns the rows of vectors that serve each item, nearest first."""
        count = min(count, len(self.vectors))
        start = np.clip(self.place - count // 2, 0, len(self.vectors) - count)
        return start[:, None] + np.arange(count)


@dataclasses.dataclass(frozen=True, eq=False)
class Demand:
    """Possible demand of every item over the forecast horizon.

    Attributes:
        ids: Items in the order of all arrays.
        edges: Start of each forecast period, and of the one after the last.
        whole: Whether sales come in whole units.
        point: Expected demand per item and period.
        errors: Past errors, or None when draws are given.
        draws: Given demand per item, sample and period.
    """

    ids: pd.Index
    edges: pd.Index
    whole: bool
    point: np.ndarray
    errors: Errors | None = None
    draws: np.ndarray | None = None

    @property
    def dates(self) -> pd.Index:
        """Returns the label of each forecast period."""
        return self.edges[:-1]

    def size(self, count: int) -> int:
        """Returns how many paths there are per item, at most count."""
        if self.draws is not None:
            return self.draws.shape[1]
        return min(count, len(self.errors.vectors))

    def paths(self, rows: np.ndarray, count: int) -> np.ndarray:
        """Returns demand per item, path and period for some items."""
        if self.draws is not None:
            return self.draws[rows]
        errors = self.errors
        picked = errors.vectors[errors.pick(count)[rows]]
        raw = picked * errors.size[rows, None, None]
        raw += self.point[rows, None, :]
        return nonnegative(np.cumsum(raw, axis=2), self.whole)


def nonnegative(total: np.ndarray, whole: bool) -> np.ndarray:
    """Turns running totals into daily demand that never goes below zero.

    A negative day lowers the days around it instead of being cut off, since
    cutting each day would raise the total of an item that sells rarely.
    """
    expected = np.maximum(total[:, :, -1].mean(axis=1), 0)
    rising = np.maximum.accumulate(np.maximum(total, 0), axis=2)
    reached = rising[:, :, -1].mean(axis=1)
    share = np.divide(
        expected, reached, out=np.ones_like(reached), where=reached > 0
    )
    rising *= np.minimum(share, 1)[:, None, None]
    if whole:
        rising = np.round(rising)
    return np.diff(rising, axis=2, prepend=0)
