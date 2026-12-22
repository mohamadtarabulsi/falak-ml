# SPDX-License-Identifier: SUL-1.0
"""Test complementary train/test rankings and trial alignment."""

import decimal

import pytest

from falak_ml.stats import dsr_pbo

_D = decimal.Decimal


def test_inverted_winners_always_overfit() -> None:
    """Count every split when each training winner loses on held-out data."""
    first = list(map(_D, [1, 2, 3, 4, -1, -2, -3, -4]))
    second = [-v for v in first]
    assert dsr_pbo.compute_pbo_cscv([first, second], n_blocks=2) == 1


def test_persistent_winner_and_odd_blocks() -> None:
    """Keep PBO at zero across block counts for a consistent winner."""
    first = list(map(_D, [1, 2, 3, 4] * 4))
    second = [-v for v in first]
    for blocks in (2, 3, 4, 5, 8):
        assert dsr_pbo.compute_pbo_cscv([first, second], n_blocks=blocks) == 0
    assert dsr_pbo.compute_pbo_cscv([first]) == 0


@pytest.mark.parametrize(
    "matrix", [[], [[]], [[1, 2, 3], [2, 1, 3]], [[1, 2, 3, 4], [2, 3, 4]]]
)
def test_malformed_trial_matrices(matrix: list[list[int]]) -> None:
    """Reject empty, undersized and misaligned trial histories.

    Args:
        matrix: Invalid collection of trial histories.
    """
    with pytest.raises(ValueError):
        dsr_pbo.compute_pbo_cscv([list(map(_D, row)) for row in matrix])


def test_train_ties_have_no_row_order_preference() -> None:
    """Average tied training winners regardless of row order."""
    first = list(map(_D, [1, 2, 1, 2]))
    second = list(map(_D, [1, 2, -1, -2]))
    # Training on the first half gives one loss among two tied winners.
    # Reversing the split gives a test tie at the median, hence a full loss.
    for rows in ([first, second], [second, first]):
        assert dsr_pbo.compute_pbo_cscv(rows, n_blocks=2) == _D("0.75")


def test_group_labels_preserve_repeated_units() -> None:
    """Keep repeated units together and reject unusable group labels."""
    first = list(map(_D, [1, -1, 2, -2, 3, -3, 4, -4]))
    matrix = [first, [-v for v in first]]
    assert dsr_pbo.compute_pbo_cscv(matrix, group_ids=["a", "b"] * 4) == 1
    for groups in ([0] * 8, [0, 1], [0] * 7 + [1]):
        with pytest.raises(ValueError):
            dsr_pbo.compute_pbo_cscv(matrix, group_ids=groups)
