# SPDX-License-Identifier: SUL-1.0
"""Checks dependent null draws and date-based grouping."""

import datetime
import math
import random

import pytest

from falak_ml.cv import label_block_null


def test_equal_blocks_preserve_internal_order_across_interleaved_rows() -> None:
    """Checks that swapping equal blocks respects the within-block keys."""
    ids = ["x", "y", "x", "y"]
    keys = [1, 2, 2, 1]
    permutation = label_block_null.position_block_permutation(
        ids, random.Random(1), keys
    )
    assert permutation == [3, 2, 1, 0]
    assert sorted(permutation) == list(range(4))


def test_unequal_lengths_cycle_short_sources() -> None:
    """Checks that a shorter source repeats to fill the target block."""
    result = label_block_null.position_block_permutation(
        ["a", "a", "a", "b", "b"], random.Random(1)
    )
    assert result == [3, 4, 3, 0, 1]


def test_empty_and_single_block_permutation() -> None:
    """Checks identity mappings when no pair of blocks can be swapped."""
    rng = random.Random(5)
    assert not label_block_null.position_block_permutation([], rng)
    assert label_block_null.position_block_permutation([1, 1], rng) == [0, 1]


def test_daily_grouping_counts_observed_utc_dates_per_series() -> None:
    """Checks that each series counts only its observed UTC dates."""
    start = datetime.datetime(2024, 4, 3, tzinfo=datetime.UTC)
    offsets = [72, 0, 1, 25, 24, 74, 24 * 7]
    times = [start + datetime.timedelta(hours=i) for i in offsets]
    ids = ["x", "x", "x", "y", "x", "y", "y"]
    groups, keys = label_block_null.daily_label_blocks(times, ids, block_size=2)
    assert groups == [
        ("x", 1),
        ("x", 0),
        ("x", 0),
        ("y", 0),
        ("x", 0),
        ("y", 0),
        ("y", 1),
    ]
    assert keys == [time.timestamp() for time in times]


def test_invalid_block_inputs_fail() -> None:
    """Rejects missing IDs, invalid sort keys and zero block sizes."""
    rng = random.Random(1)
    with pytest.raises(ValueError):
        label_block_null.position_block_permutation([1], rng, [math.nan])
    with pytest.raises(ValueError):
        label_block_null.position_block_permutation([None], rng)
    with pytest.raises(ValueError):
        label_block_null.daily_label_blocks([], [], block_size=0)


def test_block_bar_scales_by_square_root_and_requires_strict_excess() -> None:
    """Checks strict threshold crossing after square-root scaling."""
    assert label_block_null.beyond_bar(0.75, 0.5, 0.125, "iid", block_size=4)
    assert not label_block_null.beyond_bar(
        0.75, 0.5, 0.125, "block", block_size=4
    )
    assert label_block_null.beyond_bar(0.76, 0.5, 0.125, "block", block_size=4)
    assert not label_block_null.beyond_bar(
        None, 0.5, 0.125, "block", block_size=4
    )
    with pytest.raises(ValueError):
        label_block_null.beyond_bar(math.nan, 0.5, 0.1, "iid", block_size=4)
