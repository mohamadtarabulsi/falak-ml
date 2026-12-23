# SPDX-License-Identifier: SUL-1.0
"""Checks of the IDs, dates and layout of a Polars panel."""

import numpy as np
import pytest

from falak_ml.forecast import polars_alignment, polars_grid, polars_input

pl = pytest.importorskip("polars")

_DAY = 86_400 * 10**9


@pytest.mark.parametrize(
    "dtype,unit",
    [
        (pl.Date, _DAY),
        (pl.Datetime("ms"), 10**6),
        (pl.Datetime("us"), 10**3),
        (pl.Datetime("us", "UTC"), 10**3),
        (pl.Datetime("ns"), 1),
    ],
)
def test_dates_need_the_range_of_nanoseconds(dtype, unit):
    """The last valid tick passes on both sides, the next one does not."""
    last = (2**63 - 1) // unit
    ticks = pl.Series("ds", [None, -last, 0, last], pl.Int64)
    if dtype == pl.Date:
        ticks = ticks.cast(pl.Int32)
    stamps = polars_input._timestamps(  # pylint: disable=protected-access
        ticks.cast(dtype)
    )
    assert stamps.dtype == pl.Datetime("ns")
    assert stamps.cast(pl.Int64).to_list() == [
        None,
        -last * unit,
        0,
        last * unit,
    ]
    for tick in (-last - 1, last + 1):
        if tick >= 2**63:
            continue
        wrong = pl.Series("ds", [0, tick], ticks.dtype).cast(dtype)
        with pytest.raises(ValueError, match="nanosecond range"):
            polars_input._timestamps(wrong)  # pylint: disable=protected-access


@pytest.mark.parametrize("position", [0, 3, 5])
def test_blank_ids_are_found_anywhere(position):
    """A single blank ID may interrupt the rows of another series."""
    ids = ["a"] * 6
    ids[position] = " "
    with pytest.raises(ValueError, match="nonempty identifiers"):
        polars_input.identifiers(pl.DataFrame({"unique_id": ids}))


@pytest.mark.parametrize(
    "lengths,expected",
    [
        ([3], 3),
        ([1, 1, 1], 1),
        ([4, 4, 4], 4),
        ([2, 4], None),
        ([2, 1, 3], None),
        ([2, 3, 1], None),
        ([1, 2], None),
        ([3, 2], None),
    ],
)
def test_common_length_needs_equal_blocks(lengths, expected):
    """Blocks can differ although the first one divides the row count."""
    names = [f"s{number}" for number in range(len(lengths))]
    ids = pl.Series(np.repeat(names, lengths).tolist())
    assert polars_grid.common_length(ids) == expected
    if len(lengths) > 1:
        assert polars_grid.common_length(ids.reverse()) is None


@pytest.mark.parametrize("ids", ["aabb", "bbaa", "abab"])
def test_ordered_ids_are_marked(ids):
    """The mark saves every later step from comparing the text again."""
    frame = pl.DataFrame({"unique_id": list(ids), "ds": [0, 1, 2, 3]})
    result = polars_alignment.ordered(frame)["unique_id"]
    assert result.to_list() == list("aabb")
    assert result.flags["SORTED_ASC"]
