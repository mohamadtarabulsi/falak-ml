# SPDX-License-Identifier: SUL-1.0
"""Audited combinatorial and walk-forward splitters for realized labels."""

import bisect
from collections import abc
import dataclasses
import datetime
import math

from falak_ml.cv import _sklearn
from falak_ml.cv import intervals
from falak_ml.cv import lookahead
from falak_ml.cv import purged_kfold

FoldSplit = purged_kfold.FoldSplit
EvaluationLog = abc.Callable[[FoldSplit], None]
LeakageCheck = abc.Callable[[FoldSplit], bool]


@dataclasses.dataclass(frozen=True, kw_only=True)
class _Audited:
    """Validates fold boundaries before calling the optional evaluation log."""

    purge: datetime.timedelta = intervals.ZERO
    embargo: datetime.timedelta = intervals.ZERO
    feature_lookbacks: abc.Mapping[str, datetime.timedelta] | None = None
    clock: intervals.Clock = intervals.wall_time
    leakage_check_fn: LeakageCheck | None = None
    evaluation_log: EvaluationLog | None = None

    def __post_init__(self) -> None:
        intervals.Bands(self.purge, self.embargo)
        if self.feature_lookbacks is not None:
            minimum = lookahead.lookback_derived_embargo(self.feature_lookbacks)
            if self.embargo < minimum:
                raise ValueError("Embargo shorter than feature memory")

    def _data(
        self, timestamps: intervals.Times, label_ends: intervals.Times
    ) -> intervals.LabelIntervals:
        data = intervals.labels(
            timestamps, label_ends=label_ends, clock=self.clock
        )
        if tuple(sorted(data.timestamps)) != data.timestamps:
            raise ValueError("Timestamps must be in chronological order")
        return data

    def _approve(
        self, data: intervals.LabelIntervals, fold: FoldSplit
    ) -> FoldSplit:
        lookahead.audit_fold(
            data, fold, intervals.Bands(self.purge, self.embargo)
        )
        if (
            self.leakage_check_fn is not None
            and self.leakage_check_fn(fold) is not True
        ):
            raise lookahead.LookaheadError(f"Fold {fold.fold_id} rejected")
        if self.evaluation_log is not None:
            self.evaluation_log(fold)
        return fold


@dataclasses.dataclass(frozen=True, kw_only=True)
class CombinatorialPurgedSplitter(_Audited):
    """Combinatorial purged cross-validation over time or whole positions.

    Training rows may follow test rows. Use WalkForwardSplitter when a
    prediction must be fit exclusively on earlier observations.

    Attributes:
        n_groups: Number of balanced position or contiguous time groups.
        n_test_groups: Number selected as test in each combination.
        purge: Padding on each side of each test label.
        embargo: Exclusion measured forward from each test label end.
        feature_lookbacks: Optional feature memory widths bounding the embargo
            from below. All durations must use the same clock.
        clock: UTC to nondecreasing elapsed time. Defaults to wall time.
        leakage_check_fn: Extra check that must return True for admission.
        evaluation_log: Callable receiving every admitted fold before yield.

    Raises:
        ValueError: Invalid grouping, band widths or feature memory.
    """

    n_groups: int
    n_test_groups: int

    def __post_init__(self) -> None:
        super().__post_init__()
        if not 1 <= self.n_test_groups < self.n_groups:
            raise ValueError("Select at least one but fewer than all groups")

    def expected_n_splits(self) -> int:
        """Counts the possible test group selections.

        Returns:
            Number of combinations before empty folds are skipped.
        """
        return math.comb(self.n_groups, self.n_test_groups)

    def as_sklearn(
        self,
        timestamps: intervals.Times,
        *,
        label_ends: intervals.Times,
        position_ids: purged_kfold.Positions | None = None,
    ) -> _sklearn.SklearnCV:
        """Builds a reusable cv argument for scikit-learn.

        Args:
            timestamps: Sorted aware decision times in feature row order.
            label_ends: Realized label end timestamps, inclusive.
            position_ids: Optional IDs to keep together during splitting.

        Returns:
            A cross-validator with the audited splits in its folds property.
            Construction audits and logs the folds once. Training rows can
            follow test rows, as in split().

        Raises:
            ValueError: Invalid or misaligned data, or no usable folds.
            lookahead.LookaheadError: Failed audit or rejected fold.
        """
        folds = self.split(
            timestamps,
            label_ends=label_ends,
            position_ids=None if position_ids is None else tuple(position_ids),
        )
        return _sklearn.SklearnCV(
            folds,
            timestamps=timestamps,
            label_ends=label_ends,
            position_ids=position_ids,
        )

    def split(
        self,
        timestamps: intervals.Times,
        *,
        label_ends: intervals.Times,
        position_ids: purged_kfold.Positions | None = None,
    ) -> abc.Iterator[FoldSplit]:
        """Builds, audits and logs nonempty folds.

        Args:
            timestamps: Sorted aware decision times.
            label_ends: Realized label end timestamps, inclusive.
            position_ids: Optional outcome IDs to keep together.

        Yields:
            Every admissible fold in combination order.

        Raises:
            ValueError: Invalid times, clock or position groups.
            lookahead.LookaheadError: Failed audit or rejected fold.
        """
        data = self._data(timestamps, label_ends)
        folds = purged_kfold.combinations(
            data,
            intervals.Bands(self.purge, self.embargo),
            self.n_groups,
            self.n_test_groups,
            position_ids,
        )
        for fold in folds:
            if fold.n_train:
                yield self._approve(data, fold)


@dataclasses.dataclass(frozen=True, kw_only=True)
class WalkForwardSplitter(_Audited):
    """Moves half-open training and test windows forward by a fixed step.

    Window membership uses decision times. A training outcome must also
    be known strictly before the test window starts, allowing for purge
    padding. This cutoff applies even if the first test row arrives late.

    Attributes:
        train_window: Width of initial training window.
        test_window: Width of each test window.
        step: Advance per fold.
        mode: 'rolling' advances both boundaries. 'expanding' fixes the left.
        purge: Padding added to training label ends before the cutoff check.
        embargo: Gap between end of training window and start of test.
        feature_lookbacks: Feature memory widths to check against embargo.
        clock: UTC to elapsed time, used for all windows and gaps.
        leakage_check_fn: Optional extra check requiring explicit True.
        evaluation_log: Optional callable receiving admitted folds.

    Raises:
        ValueError: Nonpositive windows or step, invalid widths or mode.
    """

    train_window: datetime.timedelta
    test_window: datetime.timedelta
    step: datetime.timedelta
    mode: str = "rolling"

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.mode not in ("rolling", "expanding"):
            raise ValueError("Expected rolling or expanding mode")
        for width in (self.train_window, self.test_window, self.step):
            if not intervals.duration(width):
                raise ValueError("Window widths and step must be positive")

    def as_sklearn(
        self, timestamps: intervals.Times, *, label_ends: intervals.Times
    ) -> _sklearn.SklearnCV:
        """Builds a reusable cv argument for scikit-learn.

        Args:
            timestamps: Sorted aware decision times in feature row order.
            label_ends: Realized label end timestamps, inclusive.

        Returns:
            A cross-validator with the audited splits in its folds property.
            Construction audits and logs the folds once. Keep features,
            targets and any group IDs in the original row order.

        Raises:
            ValueError: Invalid or misaligned data, or no usable folds.
            lookahead.LookaheadError: Failed audit or rejected fold.
        """
        return _sklearn.SklearnCV(
            self.split(timestamps, label_ends=label_ends),
            timestamps=timestamps,
            label_ends=label_ends,
        )

    def _window(
        self,
        data: intervals.LabelIntervals,
        test_start: datetime.timedelta,
        fold_id: int,
        test: int,
    ) -> FoldSplit:
        starts = data.starts
        train_end = test_start - self.embargo
        left = starts[0]
        if self.mode == "rolling":
            left = train_end - self.train_window
        first = bisect.bisect_left(starts, left)
        cutoff = bisect.bisect_left(starts, train_end)
        stop = bisect.bisect_left(starts, test_start + self.test_window)
        kept, purged = [], []
        for row in range(first, cutoff):
            if data.ends[row] + self.purge >= test_start:
                purged.append(row)
            else:
                kept.append(row)
        return FoldSplit(
            fold_id,
            tuple(kept),
            tuple(range(test, stop)),
            tuple(purged),
            tuple(range(cutoff, test)),
        )

    def split(
        self, timestamps: intervals.Times, *, label_ends: intervals.Times
    ) -> abc.Iterator[FoldSplit]:
        """Walks forward until the last observed decision time.

        Args:
            timestamps: Sorted aware decision times.
            label_ends: Realized label end timestamps, inclusive.

        Yields:
            Audited nonempty folds. The last test window can be partial.

        Raises:
            ValueError: Invalid input timestamps, label ends or clock.
            lookahead.LookaheadError: Failed audit or rejected fold.
        """
        data = self._data(timestamps, label_ends)
        initial = data.starts[0] + self.train_window + self.embargo
        last = (data.starts[-1] - initial) // self.step
        fold_id = 0
        while fold_id <= last:
            start = initial + fold_id * self.step
            test = bisect.bisect_left(data.starts, start)
            delay = data.starts[test] - start
            if delay >= self.test_window:
                # Jump to the first window ending after the next decision.
                # A decision exactly on the right edge is still outside.
                fold_id += (delay - self.test_window) // self.step + 1
                continue
            fold = self._window(data, start, fold_id, test)
            if fold.n_train:
                yield self._approve(data, fold)
            fold_id += 1


def tuning_slice(
    timestamps: intervals.Times,
    *,
    label_ends: intervals.Times,
    fraction: float,
    minimum: int,
    gap: datetime.timedelta = intervals.ZERO,
    clock: intervals.Clock = intervals.wall_time,
) -> list[int]:
    """Selects early tuning rows and guarantees a later, disjoint holdout.

    Reserve the first holdout decision before purging. Backfilling dropped
    rows from the holdout would move the boundary and reuse evaluation data.

    Args:
        timestamps: Aware decision times in original row order.
        label_ends: Inclusive realized label ends.
        fraction: Requested fraction of rows for tuning, strictly in (0, 1).
        minimum: Required usable tuning rows after purging.
        gap: Additional separation required between decisions.
        clock: Elapsed-time mapping for the separation.

    Returns:
        Original row indices in chronological order. Skip tuning if the
        result is empty. Excluded rows may overlap the holdout, so the
        complement of the returned indices is unsafe as a test set.

    Raises:
        ValueError: Invalid row times, fraction, minimum or gap.
    """
    if not 0 < fraction < 1 or minimum < 1:
        raise ValueError("Need a proper fraction and positive minimum")
    intervals.duration(gap)
    data = intervals.labels(timestamps, label_ends=label_ends, clock=clock)
    order = sorted(range(len(timestamps)), key=data.timestamps.__getitem__)
    count = max(int(len(order) * fraction), minimum)
    if count >= len(order):
        return []
    boundary = data.starts[order[count]]
    selected = [
        i
        for i in order[:count]
        if data.starts[i] + gap < boundary and data.ends[i] < boundary
    ]
    return selected if len(selected) >= minimum else []
