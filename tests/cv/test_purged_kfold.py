# SPDX-License-Identifier: SUL-1.0
"""Tests for closed-interval purging, position groups and session clocks."""

import datetime
import random

import pytest

from falak_ml.cv import disjoint
from falak_ml.cv import intervals
from falak_ml.cv import purged_kfold
from falak_ml.cv import session_clock
from falak_ml.cv import walkforward

_HOUR = datetime.timedelta(hours=1)
_DAY = datetime.timedelta(days=1)
_START = datetime.datetime(2023, 2, 3, 9, tzinfo=datetime.UTC)


def _hours(*offsets: int) -> list[datetime.datetime]:
    """Returns UTC timestamps at the given hour offsets."""
    return [_START + i * _HOUR for i in offsets]


def test_time_groups_use_original_indices_and_last_remainder() -> None:
    """Checks that sorted folds retain row IDs and put extra rows last."""
    times = _hours(3, 0, 1, 4, 2)
    splits = purged_kfold.purged_kfold_indices(
        signal_ats=times, label_ends=times, n_splits=2
    )
    assert splits == [([4, 0, 3], [1, 2]), ([1, 2], [4, 0, 3])]


def test_touching_labels_are_purged_on_both_sides() -> None:
    """Checks that touching either test endpoint counts as overlap."""
    times = _hours(*range(6))
    ends = _hours(0, 2, 2, 4, 4, 5)
    splits = purged_kfold.purged_kfold_indices(
        signal_ats=times, label_ends=ends, n_splits=3
    )
    assert splits[1] == ([0, 5], [2, 3])
    assert not purged_kfold.split_band_violations(
        splits, signal_ats=times, label_ends=ends
    )


def test_embargo_starts_at_realized_end_and_only_faces_forward() -> None:
    """Checks that the embargo follows the full test label interval."""
    times = _hours(*range(9))
    ends = _hours(0, 1, 2, 5, 4, 5, 6, 7, 8)
    violations = purged_kfold.split_band_violations(
        [([0, 1, 2, 4, 5, 6, 7, 8], [3])],
        signal_ats=times,
        label_ends=ends,
        embargo=2 * _HOUR,
    )
    assert violations == [
        (0, 4, "purge"),
        (0, 5, "purge"),
        (0, 6, "embargo"),
        (0, 7, "embargo"),
    ]


def test_padding_is_symmetric_and_has_priority_over_embargo() -> None:
    """Checks that purge takes priority where exclusion bands overlap."""
    times = _hours(*range(6))
    fold = list(
        walkforward.CombinatorialPurgedSplitter(
            n_groups=6, n_test_groups=1, purge=_HOUR, embargo=2 * _HOUR
        ).split(times, label_ends=times)
    )[2]
    assert fold.purged_indices == (1, 3)
    assert fold.embargoed_indices == (4,)
    assert fold.train_indices == (0, 5)


def test_gaps_between_interleaved_positions_remain_trainable() -> None:
    """Checks that gaps between test intervals remain available to train."""
    times = _hours(*range(12))
    positions = ["first", "second", "third"] * 4
    splits = purged_kfold.purged_kfold_indices(
        signal_ats=times, label_ends=times, n_splits=3, position_ids=positions
    )
    assert splits[0] == ([1, 2, 4, 5, 7, 8, 10, 11], [0, 3, 6, 9])
    for train, test in splits:
        disjoint.check_positions(train, test, positions)


def test_position_assignment_balances_rows_with_stable_ties() -> None:
    """Checks deterministic placement of positions with unequal sizes."""
    times = _hours(*range(8))
    positions = ["a", "b", "c", "d", "e", "a", "a", "d"]
    splits = purged_kfold.purged_kfold_indices(
        signal_ats=times, label_ends=times, n_splits=2, position_ids=positions
    )
    assert splits[0] == ([1, 2, 3, 7], [0, 4, 5, 6])


@pytest.mark.parametrize("ids", [[1], [1, 1], [1, None], [1, float("nan")]])
def test_invalid_position_groups_fail(ids: list[object]) -> None:
    """Rejects IDs that cannot form two complete position groups.

    Args:
        ids: Position identifiers for two signal rows.
    """
    times = _hours(0, 1)
    with pytest.raises(ValueError):
        purged_kfold.purged_kfold_indices(
            signal_ats=times, label_ends=times, n_splits=2, position_ids=ids
        )


def test_position_guard_and_calibration_guard_are_independent() -> None:
    """Checks that distinct row indices can still share a position."""
    disjoint.assert_disjoint([0, 1], [2])
    with pytest.raises(disjoint.PositionStraddleError):
        disjoint.check_positions([0, 1], [2], ["a", "b", "a"])
    with pytest.raises(disjoint.CalibrationContaminationError, match="outer"):
        disjoint.assert_disjoint(iter([1, 2]), [0, 2], context="outer")
    with pytest.raises(TypeError):
        disjoint.assert_disjoint([0], [1.5])


def test_empty_training_set_is_explicit() -> None:
    """Checks that a fully purged fold retains its test rows."""
    splits = purged_kfold.purged_kfold_indices(
        signal_ats=_hours(0, 1), label_ends=_hours(1, 2), n_splits=2
    )
    assert splits == [([], [0]), ([], [1])]


@pytest.mark.parametrize("bad_count", [0, 1, 3])
def test_invalid_group_counts_fail(bad_count: int) -> None:
    """Rejects splits that cannot form two or more nonempty groups.

    Args:
        bad_count: Requested number of folds for two observations.
    """
    times = _hours(0, 1)
    with pytest.raises(ValueError):
        purged_kfold.purged_kfold_indices(
            signal_ats=times, label_ends=times, n_splits=bad_count
        )


@pytest.mark.parametrize(
    "ends", [None, [], [None], [_START.replace(tzinfo=None)], [_START - _HOUR]]
)
def test_invalid_label_ends_fail(ends: intervals.Times | None) -> None:
    """Rejects absent, misaligned, naive or premature end times.

    Args:
        ends: Invalid label ends for one UTC decision.
    """
    with pytest.raises(ValueError):
        intervals.labels([_START], label_ends=ends)


def test_clock_cannot_reverse_order() -> None:
    """Rejects a clock that maps later events to earlier times."""
    times = _hours(0, 1)
    with pytest.raises(ValueError, match="nondecreasing"):
        intervals.labels(times, label_ends=times, clock=lambda t: _START - t)


def test_closed_market_adds_no_time_to_embargo() -> None:
    """Checks that an embargo spans a weekend in trading time."""
    clock = session_clock.SessionClock(
        [(_START, _START + 6 * _HOUR), tuple(_hours(72, 75))]
    )
    times = _hours(5, 72, 73)
    splits = purged_kfold.purged_kfold_indices(
        signal_ats=times,
        label_ends=times,
        n_splits=3,
        embargo=_HOUR,
        clock=clock,
    )
    assert splits[0] == ([2], [0])
    assert clock(_START + 2 * _DAY) == 6 * _HOUR
    with pytest.raises(ValueError, match="cover"):
        clock(_START + 4 * _DAY)


def test_half_session_counts_as_one_session() -> None:
    """Checks that short and full sessions advance the clock equally."""
    clock = session_clock.SessionClock(
        [tuple(_hours(0, 6)), tuple(_hours(72, 75))], by_session=True
    )
    assert clock(_START + 3 * _HOUR) == _DAY / 2
    assert clock(_START + 72 * _HOUR) == _DAY
    assert clock(_START + 75 * _HOUR) == 2 * _DAY


@pytest.mark.parametrize("hours", [[], [(1, 1)], [(0, 3), (2, 5)]])
def test_missing_or_overlapping_schedule_fails(
    hours: list[tuple[int, int]],
) -> None:
    """Rejects absent, empty or overlapping sessions.

    Args:
        hours: Session start and end offsets in hours.
    """
    with pytest.raises(ValueError):
        session_clock.SessionClock(tuple(_hours(*pair)) for pair in hours)


def test_sweep_agrees_with_pairwise_oracle() -> None:
    """Compares the sweep with direct pairwise tests on random intervals."""
    rng = random.Random(214)
    rows = range(40)
    for _ in range(80):
        times = _hours(*(rng.randrange(80) for _ in rows))
        ends = [time + rng.randrange(8) * _HOUR for time in times]
        test = rng.sample(rows, rng.randint(1, 18))
        purge = rng.randrange(4) * _HOUR
        embargo = rng.randrange(8) * _HOUR
        expected = []
        for row in rows:
            if any(
                times[row] <= ends[j] + purge and ends[row] >= times[j] - purge
                for j in test
            ):
                expected.append((0, row, "purge"))
            elif any(ends[j] < times[row] <= ends[j] + embargo for j in test):
                expected.append((0, row, "embargo"))
        actual = purged_kfold.split_band_violations(
            [(rows, test)],
            signal_ats=times,
            label_ends=ends,
            purge=purge,
            embargo=embargo,
        )
        assert actual == expected


def test_negative_indices_cannot_alias_held_out_rows() -> None:
    """Python's final index and minus one can select the same row."""
    for train, held in (([-1], [2]), ([2], [-1]), ([], [0, -1])):
        with pytest.raises(ValueError, match="nonnegative"):
            disjoint.assert_disjoint(train, held)
        with pytest.raises(ValueError, match="nonnegative"):
            disjoint.check_positions(train, held, ["a", "b", "c"])


def test_violation_audit_preserves_generator_rows() -> None:
    """Checks that the bounds check leaves all rows for overlap testing."""
    times = _hours(0, 1, 1, 2, 3, 4)
    assert purged_kfold.split_band_violations(
        [(iter([0, 1, 2, 3, 4, 5]), iter([2]))],
        signal_ats=times,
        label_ends=_hours(1, 1, 2, 2, 3, 4),
        embargo=_HOUR,
    ) == [
        (0, 0, "purge"),
        (0, 1, "purge"),
        (0, 2, "purge"),
        (0, 3, "purge"),
        (0, 4, "embargo"),
    ]


@pytest.mark.parametrize("missing", [None, float("nan")])
def test_position_guard_requires_known_positions(missing: object) -> None:
    """Checks that disjointness cannot be inferred from missing IDs.

    Args:
        missing: A placeholder for an absent position ID.
    """
    for positions in (["known", missing], [missing, "known"]):
        with pytest.raises(ValueError, match="Missing position ID"):
            disjoint.check_positions([0], [1], positions)


def test_mask_cannot_hide_overlap_with_row_two() -> None:
    """A Boolean mask selecting only row two is not a list of row IDs."""
    mask = [False, False, True]
    with pytest.raises(TypeError, match="Boolean"):
        disjoint.assert_disjoint(mask, [2])
    with pytest.raises(TypeError, match="Boolean"):
        disjoint.check_positions([2], mask, ["a", "b", "c"])
    times = _hours(0, 1, 2)
    with pytest.raises(TypeError, match="Boolean"):
        purged_kfold.split_band_violations(
            [(mask, [2])], signal_ats=times, label_ends=times
        )


def test_partition_rejects_negative_aliases_on_either_side() -> None:
    """Checks row identity before a negative index can select a label."""
    times = _hours(0, 1, 2)
    data = intervals.labels(times, label_ends=times)
    for train, test in (([-1], (0,)), ([0], (-1,))):
        with pytest.raises(ValueError, match="nonnegative"):
            purged_kfold.partition(
                0, data, intervals.Bands(), train=train, test=test
            )
