# SPDX-License-Identifier: SUL-1.0
"""Resolve rolling or explicitly requested forecast origins."""

from collections import abc
import dataclasses
import datetime

import pandas as pd

from falak_ml.forecast import _calendar_errors
from falak_ml.forecast import _validation
from falak_ml.forecast.panel import _series_ids
from falak_ml.forecast.panel import _timestamps

Cutoffs = abc.Sequence[str | datetime.date] | pd.DatetimeIndex | pd.DataFrame


@dataclasses.dataclass(frozen=True)
class Requests:
    """Checked series and origins, some in series that ended since.

    Attributes:
        pairs: Series and first forecast date of every request.
        ended: Series that can stop before the last forecast lead.
    """

    pairs: pd.MultiIndex
    ended: frozenset[str]


def windows(count, step, cutoffs):
    """Checks for conflicting window specifications."""
    if cutoffs is not None:
        if count is not None or step is not None:
            raise ValueError("Pass cutoffs without windows or step")
        return 1
    return _validation.positive(3 if count is None else count, "windows")


def _pairs(cutoffs, keys):
    """Builds explicit pairs, including all IDs for shared dates."""
    if isinstance(cutoffs, pd.DataFrame):
        if len(cutoffs.columns) != 2 or set(cutoffs) != {"unique_id", "origin"}:
            raise ValueError("Expected cutoffs with unique_id and origin")
        if cutoffs.empty:
            raise ValueError("Expected nonempty cutoffs")
        return pd.MultiIndex.from_arrays(
            [_series_ids(cutoffs), _timestamps(cutoffs["origin"])],
            names=["unique_id", "origin"],
        )
    if isinstance(cutoffs, (str, bytes)) or not isinstance(
        cutoffs, (abc.Sequence, pd.DatetimeIndex)
    ):
        raise ValueError("Expected a sequence of dates or cutoffs table")
    if len(cutoffs) == 0:
        raise ValueError("Expected nonempty cutoffs")
    dates = _timestamps(pd.Series(cutoffs, name="origin"))
    return pd.MultiIndex.from_product(
        [keys, dates], names=["unique_id", "origin"]
    )


def distinct(count, cutoffs):
    """Counts each issue date once even for ID-specific cutoffs."""
    if cutoffs is None:
        return windows(count, None, None)
    # For shared cutoffs we need only one copy of the date sequence.
    pairs = _pairs(cutoffs, ("shared",))
    return pairs.get_level_values("origin").nunique()


def check(sizes, horizon, count, step, reserved=0):
    """Requires a training row before the first window of every series."""
    if sizes.min() - reserved <= horizon + (count - 1) * step:
        raise _calendar_errors.short(sizes, horizon, count, step, reserved)


def schedule(frame, horizon, count, step, cutoffs):
    """Selects the row preceding each complete forecast horizon."""
    grouped = frame.groupby("unique_id")
    tail = grouped.cumcount(ascending=False)
    if count == 0:
        return frame[tail == 0]
    if isinstance(cutoffs, Requests):
        index = pd.MultiIndex.from_frame(frame[["unique_id", "origin"]])
        return frame[index.isin(cutoffs.pairs)]
    if cutoffs is not None:
        wanted = _pairs(cutoffs, frame["unique_id"].unique())
        if wanted.has_duplicates:
            raise ValueError("Expected distinct cutoffs for each ID")
        eligible = frame[tail >= horizon]
        index = pd.MultiIndex.from_frame(eligible[["unique_id", "origin"]])
        matches = eligible[index.isin(wanted)]
        if len(matches) != len(wanted):
            missing = wanted.difference(index, sort=False)[0]
            raise ValueError(
                f"Expected complete horizons in selection data for {missing}"
            )
        return matches
    check(grouped.size(), horizon, count, step)
    last = horizon + (count - 1) * step
    return frame[tail.between(horizon, last) & ((tail - horizon) % step == 0)]
