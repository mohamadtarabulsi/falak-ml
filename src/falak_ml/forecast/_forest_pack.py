# SPDX-License-Identifier: SUL-1.0
"""Stores the trees of a forest in a third of the space, without rounding.

A forest compares inputs in 32 bits. The largest 32-bit number up to a
threshold therefore splits them exactly like the threshold itself. The order
of the rows gives the position of every child, so it needs no storage. Leaf
values keep 64 bits.
"""

import numpy as np

_FLOAT = np.dtype("<f4")
NAMES = ("features", "thresholds", "leaves")


def dtypes(width: int) -> dict[str, np.dtype]:
    """Returns the smallest types for a forest with this many inputs."""
    column = "u1" if width < np.iinfo("u1").max else "<u4"
    return {"features": np.dtype(column), "thresholds": _FLOAT}


def _offsets(branch: np.ndarray) -> np.ndarray:
    """Finds the distance from each split to its right child.

    Count one step up for a split and one step down for a leaf. The left part
    of a tree returns to the level of its split where the right part starts.
    """
    steps = np.where(branch, 1, -1)
    levels = np.cumsum(steps) - steps
    if len(levels) and np.abs(levels).max() < np.iinfo(np.int16).max:
        levels = levels.astype(np.int16)  # NumPy sorts these much faster.
    order = np.argsort(levels, kind="stable")
    same = levels[order[1:]] == levels[order[:-1]]
    result = np.zeros(len(branch), dtype=np.int64)
    result[order[:-1][same]] = np.diff(order)[same]
    result[~branch] = 0
    return result


def _rounded_down(thresholds: np.ndarray) -> np.ndarray | None:
    """Returns the largest 32-bit numbers that do not exceed the inputs."""
    with np.errstate(over="ignore"):
        result = thresholds.astype(_FLOAT)
    if not np.isfinite(result).all():
        return None
    above = result > thresholds
    result[above] = np.nextafter(result[above], _FLOAT.type(-np.inf))
    return result if np.isfinite(result).all() else None


def rounded(nodes: np.ndarray) -> np.ndarray:
    """Returns the rows of an averaged forest as they come back from a file."""
    branch = nodes[:, 0] >= 0
    thresholds = _rounded_down(nodes[branch, 1])
    if thresholds is None:
        return nodes
    result = nodes.copy()
    result[branch, 1] = thresholds
    return result


def pack(nodes: np.ndarray, width: int) -> dict[str, np.ndarray] | None:
    """Splits the rows of an averaged forest into three small arrays.

    Args:
        nodes: Rows of column, threshold or output, and right-child offset.
        width: Number of inputs.

    Returns:
        The arrays, or None for an unusual order of rows or a threshold
        outside of 32 bits.
    """
    branch = nodes[:, 0] >= 0
    if not np.array_equal(_offsets(branch), nodes[:, 2]):
        return None
    thresholds = _rounded_down(nodes[branch, 1])
    if thresholds is None:
        return None
    # Zero marks a leaf.
    features = (nodes[:, 0] + 1).astype(dtypes(width)["features"])
    return dict(
        features=features, thresholds=thresholds, leaves=nodes[~branch, 1]
    )


def unpack(arrays: dict[str, np.ndarray]) -> np.ndarray:
    """Rebuilds the rows that a forest needs for predictions."""
    features, thresholds, leaves = (arrays[name] for name in NAMES)
    branch = features > 0
    if np.count_nonzero(branch) != len(thresholds):
        raise ValueError("Tree splits and thresholds disagree")
    nodes = np.empty((len(features), 3))
    nodes[:, 0] = features.astype(float) - 1
    nodes[branch, 1] = thresholds
    nodes[~branch, 1] = leaves
    nodes[:, 2] = _offsets(branch)
    return nodes
