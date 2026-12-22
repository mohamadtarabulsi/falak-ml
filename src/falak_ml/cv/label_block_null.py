# SPDX-License-Identifier: SUL-1.0
"""Builds null draws by reassigning whole blocks of related observations."""

from collections import abc
import math
import random

from falak_ml.cv import intervals

BLOCK_NULL = "block"
IID_NULL = "iid"


def position_block_permutation(
    position_ids: abc.Sequence[abc.Hashable],
    rng: random.Random,
    order_keys: abc.Sequence[float] | None = None,
) -> list[int]:
    """Assigns each target block a single source block.

    Blocks are shuffled across the entire input. To restrict exchanges
    to one series at a time, call this function separately for each series.

    Args:
        position_ids: Block identifier for each target row.
        rng: Caller-owned source of randomness.
        order_keys: Optional sort values for rows within each block.

    Returns:
        Source row per target. Unequal block lengths require cycling shorter
        sources or truncating longer ones. Only equal lengths guarantee each
        source row appears once.

    Raises:
        ValueError: Invalid order keys or missing block identifiers.
    """
    if order_keys is not None and (
        len(order_keys) != len(position_ids)
        or not all(map(math.isfinite, order_keys))
    ):
        raise ValueError("Need one finite ordering key per row")
    blocks: dict[abc.Hashable, list[int]] = {}
    for row, key in enumerate(position_ids):
        if key is None or key != key:
            raise ValueError("Missing block identifier")
        blocks.setdefault(key, []).append(row)
    if order_keys is not None:
        for block in blocks.values():
            block.sort(key=order_keys.__getitem__)
    # Shuffle a copy so that target order stays fixed.
    sources = list(blocks.values())
    rng.shuffle(sources)
    result = [0] * len(position_ids)
    for target, source in zip(blocks.values(), sources):
        for offset, row in enumerate(target):
            result[row] = source[offset % len(source)]
    return result


def daily_label_blocks(
    timestamps: intervals.Times,
    series_ids: abc.Sequence[abc.Hashable],
    *,
    block_size: int,
) -> tuple[list[tuple[abc.Hashable, int]], list[float]]:
    """Partitions each series into runs of distinct observed UTC dates.

    Multiple decisions on one date stay together. Gaps consume no dates,
    so a block can span a weekend or a gap in data collection.

    Args:
        timestamps: Aware decision instants in any order.
        series_ids: Series identifier per row.
        block_size: Positive number of observed dates per block.

    Returns:
        Per-row block IDs and chronological sort keys for permutation.

    Raises:
        ValueError: Missing values, unequal lengths or nonpositive size.
    """
    if len(timestamps) != len(series_ids) or block_size < 1:
        raise ValueError("Check series lengths and block size")
    times = list(map(intervals.utc, timestamps))
    blocks = {}
    counts: dict[abc.Hashable, int] = {}
    for index in sorted(range(len(times)), key=times.__getitem__):
        key = series_ids[index]
        if key is None or key != key:
            raise ValueError("Missing series identifier")
        pair = (key, times[index].date())
        if pair not in blocks:
            count = counts.get(key, 0)
            blocks[pair] = (key, count // block_size)
            counts[key] = count + 1
    return (
        [blocks[key, time.date()] for key, time in zip(series_ids, times)],
        [time.timestamp() for time in times],
    )


def beyond_bar(
    score: float | None,
    floor: float,
    band: float,
    null_arm: str,
    *,
    block_size: int,
) -> bool:
    """Checks a null draw against an upper threshold for a spurious gain.

    The square-root adjustment approximates the effect of dependence
    within a block. It does not estimate a significance level.

    Args:
        score: Draw score, or None if unavailable.
        floor: Baseline score.
        band: Nonnegative allowance for independent rows.
        null_arm: 'iid' or 'block'.
        block_size: Number of dates per block.

    Returns:
        Whether a scored draw exceeds the threshold. The block allowance is
        widened by the square root of block size. Callers must separately
        reject a canary with insufficient scored draws.

    Raises:
        ValueError: Unknown arm, nonfinite scores or invalid widths.
    """
    if null_arm not in (BLOCK_NULL, IID_NULL) or block_size < 1:
        raise ValueError("Invalid null arm or block size")
    if band < 0 or not math.isfinite(band) or not math.isfinite(floor):
        raise ValueError("Invalid baseline or allowance")
    if score is None:
        return False
    if not math.isfinite(score):
        raise ValueError("Nonfinite draw")
    widen = math.sqrt(block_size) if null_arm == BLOCK_NULL else 1.0
    return score > floor + band * widen
