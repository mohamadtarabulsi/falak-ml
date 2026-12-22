# SPDX-License-Identifier: SUL-1.0
"""The shared probability levels and central interval of a seven-point grid."""

import collections.abc
import decimal

QUANTILE_LEVELS = tuple(
    decimal.Decimal(level)
    for level in ("0.01", "0.05", "0.25", "0.50", "0.75", "0.95", "0.99")
)
Grid = collections.abc.Mapping[decimal.Decimal, decimal.Decimal]


def central_band(grid: Grid) -> tuple[decimal.Decimal, decimal.Decimal]:
    """Extracts the nominal central 90% interval from a single grid.

    Args:
        grid: Seven finite Decimal quantiles keyed by probability.

    Returns:
        The lower and upper endpoints at levels 0.05 and 0.95.

    Raises:
        ValueError: The grid is incomplete, non-finite or crossed.
    """
    if grid.keys() != set(QUANTILE_LEVELS) or not all(
        isinstance(level, decimal.Decimal) for level in grid
    ):
        raise ValueError("Expected the seven Decimal probability levels")
    values = [grid[level] for level in QUANTILE_LEVELS]
    if any(
        not isinstance(value, decimal.Decimal) or not value.is_finite()
        for value in values
    ) or values != sorted(values):
        raise ValueError("Expected nondecreasing, finite Decimal quantiles")
    return values[1], values[-2]
