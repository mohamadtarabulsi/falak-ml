# SPDX-License-Identifier: SUL-1.0
"""Checks partition membership independently of label times."""

from collections import abc
import numbers
import operator


class CalibrationContaminationError(AssertionError):
    """A row was used for both fitting and calibration."""


class PositionStraddleError(ValueError):
    """One position contributed observations to both training and testing."""


def row_index(value: int) -> int:
    """Normalizes a row index without accepting masks or Python aliases.

    Args:
        value: A single integer index.

    Returns:
        Nonnegative row number.

    Raises:
        TypeError: A noninteger or a Boolean mask element was supplied.
        ValueError: The index could alias a row from the end.
    """
    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise TypeError("Use integer row indices, not a Boolean mask")
    index = operator.index(value)
    if index < 0:
        raise ValueError("Row indices must be nonnegative")
    return index


def position_id(value: abc.Hashable) -> abc.Hashable:
    """Rejects absent IDs before grouping positions or testing membership.

    Args:
        value: Position identifier for one row.

    Returns:
        The supplied position ID.

    Raises:
        ValueError: A missing ID prevents a reliable membership check.
    """
    # Distinct NaNs compare unequal, even on rows from the same position.
    if value is None or value != value:
        raise ValueError("Missing position ID")
    return value


def assert_disjoint(
    train_idx: abc.Iterable[int],
    calib_idx: abc.Iterable[int],
    *,
    context: str = "calibration",
) -> None:
    """Checks that training and calibration have no row indices in common.

    Args:
        train_idx: Row indices used for fitting.
        calib_idx: Row indices used for calibration.
        context: Description included in failure messages.

    Raises:
        CalibrationContaminationError: A row appears in both sets.
        TypeError: An index is nonintegral or Boolean.
        ValueError: An index is negative and could alias another row.
    """
    training = set(map(row_index, train_idx))
    calibration = set(map(row_index, calib_idx))
    shared = training.intersection(calibration)
    if shared:
        raise CalibrationContaminationError(
            f"{context} reused {len(shared)} rows including {min(shared)}"
        )


def check_positions(
    train: abc.Iterable[int],
    test: abc.Iterable[int],
    position_ids: abc.Sequence[abc.Hashable],
) -> None:
    """Checks that positions are disjoint across a split.

    Args:
        train: Training indices.
        test: Held-out indices.
        position_ids: Position key for every row.

    Raises:
        PositionStraddleError: A position appears on both sides.
        ValueError: An index is negative or a position ID is missing.
        TypeError: An index is nonintegral or Boolean.
        IndexError: An index exceeds the available positions.
    """
    held_out = {position_id(position_ids[row_index(i)]) for i in test}
    if any(position_id(position_ids[row_index(i)]) in held_out for i in train):
        raise PositionStraddleError("A position straddles train and test")
