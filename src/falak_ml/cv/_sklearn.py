# SPDX-License-Identifier: SUL-1.0
"""Adapts audited folds to scikit-learn without importing scikit-learn."""

from collections import abc

import numpy as np

from falak_ml.cv import disjoint
from falak_ml.cv import intervals
from falak_ml.cv import purged_kfold

_RowIndex = tuple[object, ...]


def _row_count(values: object, name: str) -> int:
    """Counts rows even for sparse matrices, whose length is ambiguous."""
    shape = getattr(values, "shape", None)
    if shape is not None:
        if name in ("groups", "position_ids") and len(shape) != 1:
            raise ValueError(f"{name} must be one-dimensional")
        if shape:
            return shape[0]
    elif isinstance(values, abc.Sized) and not isinstance(
        values, (str, bytes, abc.Mapping, abc.Set)
    ):
        return len(values)
    raise ValueError(f"{name} must have a row dimension")


def _aligned(
    size: int, expected: _RowIndex | None, **inputs: object
) -> _RowIndex | None:
    """Checks lengths and the order of any pandas-style row indices."""
    for name, values in inputs.items():
        if values is None:
            continue
        if _row_count(values, name) != size:
            raise ValueError(f"{name} must have {size} rows")
        index = getattr(values, "index", None)
        if index is not None and not callable(index):
            labels = tuple(index)
            if expected is not None and labels != expected:
                raise ValueError(f"{name} row index does not match")
            expected = labels
    return expected


class SklearnCV:
    """Reusable scikit-learn cross-validator built via splitter.as_sklearn().

    Folds are audited and logged once at construction. Keep all inputs in
    the original row order. Lengths and available row indices are checked,
    but reordering unindexed arrays cannot be detected. Supplied groups
    must respect the existing folds and never span training and testing
    within a fold.
    """

    def __init__(
        self,
        folds: abc.Iterator[purged_kfold.FoldSplit],
        *,
        timestamps: intervals.Times,
        label_ends: intervals.Times,
        position_ids: purged_kfold.Positions | None = None,
    ) -> None:
        """Snapshots the splitter output and any row index.

        Args:
            folds: Iterator from the splitter's split method.
            timestamps: Decision times in original row order.
            label_ends: Realized label ends in the same order.
            position_ids: Optional IDs used to construct the folds.

        Raises:
            ValueError: Inputs are misaligned or no folds survive.
        """
        self._size = _row_count(timestamps, "timestamps")
        self._index = _aligned(
            self._size,
            None,
            timestamps=timestamps,
            label_ends=label_ends,
            position_ids=position_ids,
        )
        self._folds = tuple(folds)
        if not self._folds:
            raise ValueError("No nonempty folds available for cross-validation")

    @property
    def folds(self) -> tuple[purged_kfold.FoldSplit, ...]:
        """Returns the original audited folds, including excluded rows."""
        return self._folds

    def _check(
        self,
        features: object,
        targets: object,
        groups: purged_kfold.Positions | None,
    ) -> None:
        _aligned(self._size, self._index, X=features, y=targets, groups=groups)
        if groups is not None:
            ids = tuple(groups)
            for fold in self._folds:
                disjoint.check_positions(
                    fold.train_indices, fold.test_indices, ids
                )

    def get_n_splits(
        self,
        X: object = None,  # pylint: disable=invalid-name
        y: object = None,
        groups: purged_kfold.Positions | None = None,
    ) -> int:
        """Counts admitted folds after checking any supplied data.

        Args:
            X: Optional features in original row order.
            y: Optional targets in the same order.
            groups: Optional group IDs to check for train/test overlap.

        Returns:
            Number of nonempty audited folds.

        Raises:
            ValueError: Inputs are misaligned or groups span a split.
        """
        self._check(X, y, groups)
        return len(self._folds)

    def split(
        self,
        X: object,  # pylint: disable=invalid-name
        y: object = None,
        groups: purged_kfold.Positions | None = None,
    ) -> abc.Iterator[tuple[np.ndarray, np.ndarray]]:
        """Provides fresh positional index arrays for each call.

        Args:
            X: Features in original row order.
            y: Optional targets in the same order.
            groups: Optional group IDs to check for train/test overlap.

        Returns:
            Iterator of train and test index arrays in audit order.

        Raises:
            ValueError: Inputs are misaligned or groups span a split.
        """
        if X is None:
            raise ValueError("X must have a row dimension")
        self._check(X, y, groups)
        return (
            (
                np.asarray(fold.train_indices, dtype=np.intp),
                np.asarray(fold.test_indices, dtype=np.intp),
            )
            for fold in self._folds
        )
