# SPDX-License-Identifier: SUL-1.0
"""Checks when features become available and audits split boundaries."""

import bisect
from collections import abc
import datetime
import itertools

from falak_ml.cv import disjoint
from falak_ml.cv import intervals
from falak_ml.cv import purged_kfold


class LookaheadError(ValueError):
    """A feature or training observation violates the information boundary."""


def lookback_derived_embargo(
    feature_lookbacks: abc.Mapping[str, datetime.timedelta],
) -> datetime.timedelta:
    """Returns the longest declared feature memory in the splitter clock.

    Args:
        feature_lookbacks: Nonempty map from features to nonnegative widths.

    Returns:
        Maximum lookback in the same units as the input durations.

    Raises:
        ValueError: Missing declarations or invalid durations.
    """
    if not feature_lookbacks:
        raise ValueError("Missing feature lookbacks")
    return max(map(intervals.duration, feature_lookbacks.values()))


def check_availability(
    timestamps: intervals.Times,
    *,
    available_at: intervals.Times,
    bar_ends: intervals.Times | None = None,
    bar_period: datetime.timedelta | None = None,
) -> None:
    """Requires feature availability strictly before each decision.

    A matching timestamp cannot establish that publication came first.
    Supply actual close and publication times for delayed feeds or bars
    whose duration changes with the session.

    Args:
        timestamps: Aware decision times.
        available_at: Latest input publication timestamps. For fixed-width
            bars with bar_period supplied, pass bar opening times instead.
        bar_ends: Optional actual completion times, e.g. session closes for
            daily features. The later of publication and completion counts.
        bar_period: Optional fixed width for open-stamped bars.

    Raises:
        ValueError: Missing, naive, inconsistent or nonpositive inputs.
        LookaheadError: A feature could contain future information.
    """
    if (
        available_at is None
        or len(timestamps) == 0
        or len(timestamps) != len(available_at)
    ):
        raise ValueError("Need one availability time per decision")
    if bar_ends is not None and len(bar_ends) != len(timestamps):
        raise ValueError("Need one bar end per decision")
    if bar_period is not None and not intervals.duration(bar_period):
        raise ValueError("Bar period must be positive")
    for index, decision in enumerate(timestamps):
        known = intervals.utc(available_at[index])
        if bar_period is not None:
            known += bar_period
        if bar_ends is not None:
            known = max(known, intervals.utc(bar_ends[index]))
        if known >= intervals.utc(decision):
            raise LookaheadError(f"Feature unavailable before row {index}")


def audit_fold(
    data: intervals.LabelIntervals,
    fold: purged_kfold.FoldSplit,
    bands: intervals.Bands,
) -> None:
    """Checks train/test separation without reusing the purge algorithm.

    Args:
        data: Validated label intervals.
        fold: Original indices of a proposed split.
        bands: Symmetric purge and forward embargo.

    Raises:
        LookaheadError: Empty partition or contaminated training set.
        TypeError: An index is nonintegral or Boolean.
        ValueError: Invalid or repeated row indices.
    """
    if not fold.n_train or not fold.n_test:
        raise LookaheadError(f"Fold {fold.fold_id} has an empty partition")
    for rows in (fold.train_indices, fold.test_indices):
        unique = set(map(disjoint.row_index, rows))
        if len(unique) != len(rows) or max(unique) >= len(data.starts):
            raise ValueError("Invalid or repeated row indices")
    train = sorted(fold.train_indices, key=data.starts.__getitem__)
    starts = [data.starts[i] for i in train]
    # A short recent training label can hide a long earlier one.
    ends = (data.ends[i] for i in train)
    prefix_max_end = list(itertools.accumulate(ends, max))
    for row in fold.test_indices:
        left = data.starts[row] - bands.purge
        right = data.ends[row] + max(bands.purge, bands.embargo)
        # Labels starting by the right edge must end before the left.
        stop = bisect.bisect_right(starts, right)
        if stop and prefix_max_end[stop - 1] >= left:
            raise LookaheadError(
                f"Fold {fold.fold_id} violates separation at test row {row}"
            )
