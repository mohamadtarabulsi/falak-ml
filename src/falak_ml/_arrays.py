# SPDX-License-Identifier: SUL-1.0
"""Validates arrays shared by training, forecasting and monitoring."""

import numpy as np
from numpy import typing as npt


def numeric(
    values: npt.ArrayLike, shape: tuple[int, ...], name: str = "values"
) -> npt.NDArray[np.float64]:
    """Checks a dense array before converting it to double precision.

    Args:
        values: Array of real numbers with no masked entries.
        shape: Required dimensions.
        name: Description of the input for error messages.

    Returns:
        An array of finite float64 values.

    Raises:
        ValueError: Invalid shape, mask, type, range or integer rounding.
    """
    # np.asarray silently exposes the underlying data at masked positions.
    if np.ma.is_masked(values):
        raise ValueError(f"Masked entries are unsupported for {name}")
    array = np.asarray(values)
    if array.shape != shape or array.dtype.kind not in "iuf":
        raise ValueError(f"Expected numeric {name} with shape {shape}")
    with np.errstate(over="ignore"):
        result = array.astype(np.float64, copy=False)
    if not np.isfinite(result).all():
        raise ValueError(f"Expected finite {name}")
    if array.dtype.kind in "iu" and array.dtype.itemsize >= 8:
        # NumPy may promote an integer to float64 before comparing it.
        # Use exact Python integers only where float64 can lose a bit.
        large = array[np.abs(result) >= 2**53]
        if any(int(value) != int(float(value)) for value in large):
            raise ValueError(f"Integer precision loss in {name}")
    if array.dtype.itemsize > 8 and np.any(
        (result == np.trunc(result)) & (array != result)
    ):
        raise ValueError(f"Conversion would round {name} to an integer")
    return result


def ordered(groups: dict[tuple, np.ndarray]) -> dict[tuple, np.ndarray]:
    """Orders groups by the first row of each label, one key after another.

    The order pandas gives to groups with several keys depends on its version.
    """
    first = [{} for _ in next(iter(groups), ())]
    for key, rows in groups.items():
        for places, label in zip(first, key):
            places[label] = min(places.get(label, rows[0]), rows[0])

    def place(key: tuple) -> list[int]:
        return [places[label] for places, label in zip(first, key)]

    return {key: groups[key] for key in sorted(groups, key=place)}


def in_range(*results: npt.ArrayLike) -> None:
    """Checks results of matrix products inside a np.errstate block.

    NumPy's own wheels for Apple silicon can't report an overflow in a matrix
    product, so np.errstate(over="raise") alone would let infinity or NaN pass.

    Args:
        *results: Real arrays or numbers that depend on matrix products.

    Raises:
        FloatingPointError: A value is infinite or NaN.
    """
    if not all(np.isfinite(result).all() for result in results):
        raise FloatingPointError("overflow encountered in a matrix product")
