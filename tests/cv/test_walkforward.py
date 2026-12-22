# SPDX-License-Identifier: SUL-1.0
"""Regression tests for fold admission and temporal boundaries."""

import datetime
import itertools

import pytest

from falak_ml.cv import intervals
from falak_ml.cv import lookahead
from falak_ml.cv import walkforward

_DAY = datetime.timedelta(days=1)
_START = datetime.datetime(2024, 1, 5, tzinfo=datetime.UTC)


def _times(count: int) -> list[datetime.datetime]:
    """Returns the requested number of daily UTC timestamps."""
    return [_START + i * _DAY for i in range(count)]


def test_cpcv_uses_every_choice_once_in_order() -> None:
    """Checks all test group combinations in lexicographic order."""
    splitter = walkforward.CombinatorialPurgedSplitter(
        n_groups=5, n_test_groups=2
    )
    times = _times(15)
    folds = list(splitter.split(times, label_ends=times))
    assert len(folds) == splitter.expected_n_splits() == 10
    for fold, groups in zip(folds, itertools.combinations(range(5), 2)):
        assert fold.test_indices == tuple(
            i for i in range(15) if i // 3 in groups
        )
        assert fold.n_test == 6 and fold.n_train == 9
        assert set(fold.train_indices).isdisjoint(fold.test_indices)


def test_cpcv_preserves_interleaved_positions_during_audit() -> None:
    """Checks the embargo after each disjoint test interval."""
    times = _times(30)
    splitter = walkforward.CombinatorialPurgedSplitter(
        n_groups=5, n_test_groups=2, embargo=_DAY
    )
    positions = list("abcde" * 6)
    folds = list(
        splitter.split(times, label_ends=times, position_ids=positions)
    )
    assert len(folds) == splitter.expected_n_splits()
    first = folds[0]
    assert first.train_indices == tuple(i for i in range(30) if i % 5 >= 3)
    assert first.embargoed_indices == tuple(range(2, 30, 5))


def test_cpcv_skips_empty_folds_and_logs_survivors_once() -> None:
    """Checks that the log contains exactly the folds yielded in order."""
    records = []
    times = _times(4)
    ends = [times[2], *times[1:]]
    splitter = walkforward.CombinatorialPurgedSplitter(
        n_groups=4, n_test_groups=1, embargo=_DAY, evaluation_log=records.append
    )
    folds = list(splitter.split(times, label_ends=ends))
    assert [fold.fold_id for fold in folds] == [1, 2, 3]
    assert records == folds


@pytest.mark.parametrize("response", [None, False])
def test_extra_check_must_approve_before_logging(response: bool | None) -> None:
    """Checks that a fold needs explicit approval before logging.

    Args:
        response: Nonaffirmative result from the additional leakage check.
    """
    records = []
    times = _times(4)
    splitter = walkforward.CombinatorialPurgedSplitter(
        n_groups=2,
        n_test_groups=1,
        evaluation_log=records.append,
        leakage_check_fn=lambda fold: response,
    )
    with pytest.raises(lookahead.LookaheadError):
        next(splitter.split(times, label_ends=times))
    assert not records


def test_logging_failure_cannot_silently_admit_a_fold() -> None:
    """Checks that a failed log write prevents the fold from being used."""

    def unavailable(_: walkforward.FoldSplit) -> None:
        """Simulates an inaccessible evaluation log."""
        raise RuntimeError("unavailable")

    splitter = walkforward.CombinatorialPurgedSplitter(
        n_groups=2, n_test_groups=1, evaluation_log=unavailable
    )
    times = _times(4)
    with pytest.raises(RuntimeError, match="unavailable"):
        next(splitter.split(times, label_ends=times))


def test_ends_are_mandatory_and_order_is_checked() -> None:
    """Rejects missing label ends and decisions in reverse order."""
    times = _times(4)
    splitter = walkforward.CombinatorialPurgedSplitter(
        n_groups=2, n_test_groups=1
    )
    with pytest.raises(TypeError, match="label_ends"):
        # Omitting label_ends must fail before the generator runs.
        splitter.split(times)  # pylint: disable=missing-kwoa
    with pytest.raises(ValueError):
        next(splitter.split(times, label_ends=None))
    with pytest.raises(ValueError, match="chronological"):
        next(splitter.split(times[::-1], label_ends=times[::-1]))


def test_independent_audit_catches_long_early_training_label() -> None:
    """Checks that the audit catches early labels reaching into the test."""
    times = _times(6)
    ends = [times[4], *times[1:]]
    data = intervals.labels(times, label_ends=ends)
    contaminated = walkforward.FoldSplit(0, (1, 2, 0), (3,), (), ())
    with pytest.raises(lookahead.LookaheadError):
        lookahead.audit_fold(data, contaminated, intervals.Bands())


def test_independent_audit_catches_forward_embargo() -> None:
    """Checks the inclusive upper boundary of a forward embargo."""
    times = _times(6)
    data = intervals.labels(times, label_ends=times)
    fold = walkforward.FoldSplit(0, (0, 5), (3,), (), ())
    lookahead.audit_fold(data, fold, intervals.Bands(embargo=_DAY))
    with pytest.raises(lookahead.LookaheadError):
        lookahead.audit_fold(data, fold, intervals.Bands(embargo=2 * _DAY))


@pytest.mark.parametrize("train", [(), (0, 0), (-1,), (6,), (3,)])
def test_independent_audit_rejects_bad_indices(train: tuple[int, ...]) -> None:
    """Rejects invalid indices and rows shared across partitions.

    Args:
        train: Empty, repeated, out-of-range or shared row indices.
    """
    times = _times(6)
    data = intervals.labels(times, label_ends=times)
    fold = walkforward.FoldSplit(0, train, (3,), (), ())
    with pytest.raises(ValueError):
        lookahead.audit_fold(data, fold, intervals.Bands())


def test_feature_memory_sets_minimum_embargo() -> None:
    """Checks that the longest feature lookback sets the embargo floor."""
    lookbacks = {"short": _DAY, "long": 2 * _DAY}
    assert lookahead.lookback_derived_embargo(lookbacks) == 2 * _DAY
    with pytest.raises(ValueError, match="memory"):
        walkforward.CombinatorialPurgedSplitter(
            n_groups=2,
            n_test_groups=1,
            embargo=_DAY,
            feature_lookbacks=lookbacks,
        )
    with pytest.raises(ValueError):
        lookahead.lookback_derived_embargo({})
    with pytest.raises(ValueError):
        lookahead.lookback_derived_embargo({"invalid": -_DAY})


def test_rejects_unfinished_or_unpublished_daily_bar() -> None:
    """Checks that bars must close and be published before a decision."""
    close = _START + datetime.timedelta(hours=16)
    decision = close - datetime.timedelta(hours=2)
    with pytest.raises(lookahead.LookaheadError):
        lookahead.check_availability(
            [decision], available_at=[_START], bar_ends=[close]
        )
    with pytest.raises(lookahead.LookaheadError):
        lookahead.check_availability(
            [decision], available_at=[_START], bar_period=_DAY
        )
    with pytest.raises(lookahead.LookaheadError):
        lookahead.check_availability(
            [decision], available_at=[close], bar_ends=[close - _DAY]
        )
    lookahead.check_availability(
        [decision], available_at=[_START], bar_ends=[close - _DAY]
    )


def test_availability_is_strict_and_uses_the_instant() -> None:
    """Checks strict timestamp ordering across different UTC offsets."""
    offset = datetime.timezone(datetime.timedelta(hours=-7))
    same = _START.astimezone(offset)
    with pytest.raises(lookahead.LookaheadError):
        lookahead.check_availability([_START], available_at=[same])
    lookahead.check_availability(
        [_START], available_at=[same - datetime.timedelta(microseconds=1)]
    )


def test_invalid_availability_raises() -> None:
    """Rejects missing timestamps and a zero bar duration."""
    with pytest.raises(ValueError):
        lookahead.check_availability([_START], available_at=[])
    with pytest.raises(ValueError):
        lookahead.check_availability([_START], available_at=[None])
    with pytest.raises(ValueError):
        lookahead.check_availability(
            [_START], available_at=[_START - _DAY], bar_ends=[]
        )
    with pytest.raises(ValueError):
        lookahead.check_availability(
            [_START], available_at=[_START - _DAY], bar_period=intervals.ZERO
        )


@pytest.mark.parametrize("mode", ["rolling", "expanding"])
def test_walk_forward_windows_and_purge(mode: str) -> None:
    """Checks purging, embargo and the final partial test window.

    Args:
        mode: Training window policy for successive folds.
    """
    times = _times(10)
    ends = times.copy()
    ends[2] = times[4]
    splitter = walkforward.WalkForwardSplitter(
        train_window=4 * _DAY,
        test_window=2 * _DAY,
        step=2 * _DAY,
        mode=mode,
        purge=_DAY,
        embargo=_DAY,
    )
    first, second, third = splitter.split(times, label_ends=ends)
    assert first.train_indices == (0, 1, 3)
    assert first.purged_indices == (2,)
    assert first.embargoed_indices == (4,)
    assert first.test_indices == (5, 6)
    start = 0 if mode == "expanding" else 2
    assert second.train_indices == tuple(range(start, 6))
    assert second.test_indices == (7, 8)
    assert third.test_indices == (9,)


@pytest.mark.parametrize("count", [1, 99, 100, 101])
def test_tuning_never_consumes_the_holdout(count: int) -> None:
    """Checks that tuning leaves at least one observation for testing.

    Args:
        count: Sample size near or below the tuning minimum.
    """
    times = _times(count)
    rows = walkforward.tuning_slice(
        times, label_ends=times, fraction=0.25, minimum=100
    )
    assert rows == (list(range(100)) if count > 100 else [])


def test_tuning_purges_past_labels_and_applies_gap() -> None:
    """Checks that tuning excludes long labels and respects the gap."""
    times = _times(10)[::-1]
    ends = times.copy()
    ends[9] = times[4]
    rows = walkforward.tuning_slice(
        times, label_ends=ends, fraction=0.5, minimum=3, gap=_DAY
    )
    assert rows == [8, 7, 6]


def test_tuning_requires_a_strictly_later_holdout() -> None:
    """Rejects a holdout tied with the final tuning decision."""
    times = _times(4) + [_START + 3 * _DAY]
    assert not walkforward.tuning_slice(
        times, label_ends=times, fraction=0.8, minimum=4
    )


def test_audit_rejects_boolean_indices() -> None:
    """A mask can select row two while its elements all compare below two."""
    times = _times(3)
    data = intervals.labels(times, label_ends=times)
    masked = walkforward.FoldSplit(0, (False, False, True), (2,), (), ())
    with pytest.raises(TypeError, match="Boolean"):
        lookahead.audit_fold(data, masked, intervals.Bands())


def test_repeated_times_and_nested_training_labels() -> None:
    """Checks each tied cohort and the cutoff before a delayed first test."""
    days = _times(10)
    times = [days[i] for i in (0, 0, 1, 2, 2, 4, 4, 6, 6, 9)]
    ends = [days[i] for i in (8, 2, 3, 2, 4, 4, 7, 6, 8, 9)]
    splitter = walkforward.WalkForwardSplitter(
        train_window=2 * _DAY,
        embargo=_DAY,
        test_window=2 * _DAY,
        step=2 * _DAY,
        mode="expanding",
    )
    first, second, last = splitter.split(times, label_ends=ends)
    assert first == walkforward.FoldSplit(0, (1,), (5, 6), (0, 2), (3, 4))
    assert second == walkforward.FoldSplit(
        1, (1, 2, 3, 4), (7, 8), (0,), (5, 6)
    )
    assert last == walkforward.FoldSplit(3, tuple(range(9)), (9,), (), ())


def test_sparse_windows_preserve_fold_ids_and_exclude_right_edge() -> None:
    """Checks every overlapping window after a long gap between decisions."""
    second = datetime.timedelta(seconds=1)
    times = [_START, _START + _DAY, _START + _DAY]
    splitter = walkforward.WalkForwardSplitter(
        train_window=second,
        test_window=3 * second,
        step=second,
        mode="expanding",
    )
    assert list(splitter.split(times, label_ends=times)) == [
        walkforward.FoldSplit(i, (0,), (1, 2), (), ())
        for i in (86_397, 86_398, 86_399)
    ]


def test_step_can_jump_past_a_decision() -> None:
    """Checks gaps where no test window contains the next observed row."""
    times = [_START + day * _DAY for day in (0, 10, 11, 12, 13)]
    splitter = walkforward.WalkForwardSplitter(
        train_window=_DAY,
        test_window=_DAY,
        step=4 * _DAY,
        mode="expanding",
    )
    assert list(splitter.split(times, label_ends=times)) == [
        walkforward.FoldSplit(3, (0, 1, 2, 3), (4,), (), ())
    ]
