# SPDX-License-Identifier: SUL-1.0
"""Purged k-fold cross-validation and combinatorial fold construction."""

from collections import abc
import dataclasses
import datetime
import itertools

from falak_ml.cv import disjoint
from falak_ml.cv import intervals

Positions = abc.Sequence[abc.Hashable]
IndexPair = tuple[abc.Iterable[int], abc.Iterable[int]]


@dataclasses.dataclass(frozen=True)
class FoldSplit:
    """Original row indices for one fold, each in chronological order.

    With overlapping exclusion rules a row is recorded as purged. A fold
    can have an empty training set when all its candidates are excluded.

    Attributes:
        fold_id: Zero-based index of the proposed split.
        train_indices: Rows retained for fitting.
        test_indices: Held-out observations.
        purged_indices: Candidates overlapping the padded test intervals.
        embargoed_indices: Other candidates in the forward exclusion.
    """

    fold_id: int
    train_indices: tuple[int, ...]
    test_indices: tuple[int, ...]
    purged_indices: tuple[int, ...]
    embargoed_indices: tuple[int, ...]

    @property
    def n_train(self) -> int:
        """Returns the surviving training count."""
        return len(self.train_indices)

    @property
    def n_test(self) -> int:
        """Returns the test count."""
        return len(self.test_indices)


def _groups(
    order: list[int], count: int, position_ids: Positions | None
) -> list[list[int]]:
    """Builds contiguous time groups or balances rows by whole position."""
    if count < 2 or count > len(order):
        raise ValueError("Need at least two groups and one row per group")
    if position_ids is None:
        width = len(order) // count
        groups = [order[i * width : (i + 1) * width] for i in range(count)]
        groups[-1].extend(order[count * width :])
        return groups

    if len(position_ids) != len(order):
        raise ValueError("Need one position ID per row")
    by_position: dict[abc.Hashable, list[int]] = {}
    for row in order:
        key = disjoint.position_id(position_ids[row])
        by_position.setdefault(key, []).append(row)
    if len(by_position) < count:
        raise ValueError("Need one distinct position per group")
    groups = [[] for _ in range(count)]
    # Dict order preserves the first decision for each position.
    # Choosing the first smallest group keeps equal-size ties reproducible.
    for rows in by_position.values():
        min(groups, key=len).extend(rows)
    return groups


def partition(
    fold_id: int,
    data: intervals.LabelIntervals,
    bands: intervals.Bands,
    *,
    train: abc.Iterable[int],
    test: tuple[int, ...],
) -> FoldSplit:
    """Partitions training candidates by their relation to test labels.

    Args:
        fold_id: Identifier carried into the result.
        data: Validated labels.
        bands: Exclusion widths on the data clock.
        train: Candidate training indices.
        test: Held-out indices.

    Returns:
        Training survivors, held-out rows and both exclusion lists.

    Raises:
        TypeError: An index is nonintegral or Boolean.
        ValueError: An index is negative or no test rows were supplied.
        IndexError: A row index is out of bounds.
    """
    sweep = intervals.IntervalSweepPurge(data, test, bands)
    kept, purged, embargoed = [], [], []
    for row in map(disjoint.row_index, train):
        verdict = sweep.verdict(data.starts[row], data.ends[row])
        if verdict == "purge":
            purged.append(row)
        elif verdict == "embargo":
            embargoed.append(row)
        else:
            kept.append(row)
    return FoldSplit(
        fold_id, tuple(kept), test, tuple(purged), tuple(embargoed)
    )


def combinations(
    data: intervals.LabelIntervals,
    bands: intervals.Bands,
    n_groups: int,
    n_test_groups: int,
    position_ids: Positions | None,
) -> abc.Iterator[FoldSplit]:
    """Yields each choice of test groups in lexicographic order.

    Args:
        data: Validated labels.
        bands: Exclusion widths on the data clock.
        n_groups: Total number of groups.
        n_test_groups: Groups selected per fold.
        position_ids: Optional outcomes to keep together.

    Yields:
        A partition, including empty training sets, for each choice.

    Raises:
        ValueError: Invalid grouping.
    """
    if not 1 <= n_test_groups < n_groups:
        raise ValueError("Must hold out at least one but fewer than all groups")
    order = sorted(range(len(data.timestamps)), key=data.timestamps.__getitem__)
    groups = _groups(order, n_groups, position_ids)
    for fold_id, choice in enumerate(
        itertools.combinations(groups, n_test_groups)
    ):
        held_out = set(itertools.chain.from_iterable(choice))
        train = [row for row in order if row not in held_out]
        test = tuple(row for row in order if row in held_out)
        if position_ids is not None:
            disjoint.check_positions(train, test, position_ids)
        yield partition(fold_id, data, bands, train=train, test=test)


def purged_kfold_indices(
    *,
    signal_ats: intervals.Times,
    label_ends: intervals.Times,
    n_splits: int,
    purge: datetime.timedelta = intervals.ZERO,
    embargo: datetime.timedelta = intervals.ZERO,
    clock: intervals.Clock = intervals.wall_time,
    position_ids: Positions | None = None,
) -> list[tuple[list[int], list[int]]]:
    """Builds purged folds, sorting inputs stably by decision time.

    Args:
        signal_ats: Decision timestamps.
        label_ends: Inclusive realized label ends, one per decision.
        n_splits: Number of groups. The last time group gets any remainder.
        purge: Padding on both sides of every test label interval.
        embargo: Exclusion after each test label ends, concurrent with purge.
        clock: Optional elapsed-time mapping for variable-length sessions.
        position_ids: Keep rows sharing an outcome in one balanced group.

    Returns:
        Train/test pairs indexing the original inputs. Training may be empty.

    Raises:
        ValueError: Invalid timestamps, grouping, clock or widths.
    """
    data = intervals.labels(signal_ats, label_ends=label_ends, clock=clock)
    bands = intervals.Bands(purge, embargo)
    folds = combinations(data, bands, n_splits, 1, position_ids)
    return [(list(f.train_indices), list(f.test_indices)) for f in folds]


def split_band_violations(
    splits: abc.Iterable[IndexPair],
    *,
    signal_ats: intervals.Times,
    label_ends: intervals.Times,
    purge: datetime.timedelta = intervals.ZERO,
    embargo: datetime.timedelta = intervals.ZERO,
    clock: intervals.Clock = intervals.wall_time,
) -> list[tuple[int, int, str]]:
    """Reports violations in user-supplied folds.

    Args:
        splits: Training/test index pairs.
        signal_ats: Decision times in original row order.
        label_ends: Inclusive realized label ends.
        purge: Symmetric exclusion width.
        embargo: Forward exclusion width.
        clock: Elapsed-time mapping shared with the splitter.

    Returns:
        Triples of zero-based fold number, training row and violation kind.
        A purge takes precedence if the same row also violates the embargo.

    Raises:
        TypeError: An index is nonintegral or Boolean.
        ValueError: Invalid data, widths, indices or empty test.
    """
    data = intervals.labels(signal_ats, label_ends=label_ends, clock=clock)
    bands = intervals.Bands(purge, embargo)
    violations = []
    for number, (train, test) in enumerate(splits):
        # Bounds checks must not consume a one-shot index iterator.
        train, test = tuple(train), tuple(test)
        if any(
            i < 0 or i >= len(signal_ats) for i in itertools.chain(train, test)
        ):
            raise ValueError("Row outside data")
        sweep = intervals.IntervalSweepPurge(data, test, bands)
        for row in map(disjoint.row_index, train):
            reason = sweep.verdict(data.starts[row], data.ends[row])
            if reason:
                violations.append((number, row, reason))
    return violations
