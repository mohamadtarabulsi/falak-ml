# SPDX-License-Identifier: SUL-1.0
"""Screens labeled history for feature patterns that warrant a leakage audit."""

import dataclasses
import datetime

import numpy as np
from numpy import typing as npt

from falak_ml import _arrays
from falak_ml import _drift
from falak_ml import dataset
from falak_ml.cv import intervals

_Array = npt.NDArray[np.float64]


@dataclasses.dataclass(frozen=True)
class Finding:
    """One diagnostic on the selected historical rows.

    Attributes:
        feature: Column to investigate.
        reason: Machine-readable name of the matched pattern.
        observations: Number of rows or aligned pairs compared.
        related_feature: First matching column for duplicate features.
    """

    feature: str
    reason: str
    observations: int
    related_feature: str | None = None


def _scaled(values: _Array) -> _Array:
    """Maps a nonconstant column to [0, 1], including extreme spans."""
    low, high = float(values.min()), float(values.max())
    if high - low == float("inf"):
        values = values * 0.5
        low, high = low * 0.5, high * 0.5
    return (values - low) / (high - low)


def _recoded(scaled: _Array, other: _Array) -> bool:
    # Both signs of an affine recoding become an identity or reflection.
    return bool(
        np.max(np.abs(scaled - other)) <= 1e-12
        or np.max(np.abs(scaled + other - 1)) <= 1e-12
    )


def _proxy(column: _Array, target: _Array, scaled_target: _Array) -> str | None:
    if np.array_equal(column, target):
        return "target_copy"
    if len(target) < 4:
        if np.isin(target, (0, 1)).all() and np.array_equal(column, 1 - target):
            return "affine_target"
        return None
    scaled = _scaled(column)
    if _recoded(scaled, scaled_target):
        return "affine_target"
    if len(target) < 20:
        return None
    if np.isin(target, (0, 1)).all():
        zeros, ones = column[target == 0], column[target == 1]
        if min(len(zeros), len(ones)) >= 5 and (
            zeros.max() < ones.min() or ones.max() < zeros.min()
        ):
            return "class_separation"
    # Bounded inputs avoid overflow in the covariance calculation.
    if abs(np.corrcoef(scaled, scaled_target)[0, 1]) >= 0.999:
        return "near_perfect_correlation"
    return None


def _same(column: _Array, target: _Array) -> bool:
    """Matches a column with neighboring outcomes in any linear unit."""
    if column.min() == column.max():
        return False
    if np.array_equal(column, target):
        return True
    # In other units, a flag soon matches a few outcomes by chance.
    _, counts = np.unique(target, return_counts=True)
    if len(target) < 20 or len(target) - counts.max() < 5:
        return False
    return _recoded(_scaled(column), _scaled(target))


def _shift(
    data: dataset.Dataset,
    index: int,
    column: _Array,
    target: _Array,
    ends: tuple[datetime.datetime, ...],
) -> str | None:
    """Checks adjacent copies only when the source label was unavailable."""
    if _same(column[:-1], target[1:]):
        return "next_target"
    if _same(column[1:], target[:-1]):
        for row, end in enumerate(ends[:-1], start=1):
            published = (
                data.feature_times[row][index]
                if data.feature_times
                else data.available_at[row]
            )
            if end > intervals.utc(published):
                return "unresolved_previous_target"
    return None


def scan(data: dataset.Dataset) -> tuple[Finding, ...]:
    """Checks selected features against known outcomes without fitting a model.

    Only use labeled development data. Scanning a sealed test set can affect
    feature selection and invalidate its independence. A finding is a reason
    to inspect provenance, and a clean scan cannot establish causality.

    Args:
        data: Chronological labeled rows with numeric features and outcomes.

    Returns:
        Findings in feature order. Adjacent label checks require at least
        eight pairs (20 for a rescaled copy) and distinct decision times
        throughout the dataset.

    Raises:
        ValueError: Invalid data, missing outcomes or late feature timestamps.
    """
    values, ends = _drift.validate(data)
    if data.y is None:
        raise ValueError("A leakage scan requires labeled observations")
    count = len(values)
    target = _arrays.numeric(data.y, (count,), "outcomes")
    scaled = _scaled(target) if target.min() != target.max() else None
    adjacent = (
        count >= 9
        and len(set(map(intervals.utc, data.decision_times))) == count
    )
    findings = []
    seen: dict[int, list[int]] = {}
    for index, column in enumerate(values.T):
        name = data.features[index]
        # Normalize signed zeros for hashing. Compare the actual values to
        # avoid reporting a duplicate based on a hash collision.
        key = hash((column + 0.0).tobytes())
        candidates = seen.setdefault(key, [])
        for other in candidates:
            if np.array_equal(column, values[:, other]):
                findings.append(
                    Finding(
                        name, "duplicate_feature", count, data.features[other]
                    )
                )
                break
        else:
            candidates.append(index)
        if scaled is None or column.min() == column.max():
            continue
        reason = _proxy(column, target, scaled)
        if reason:
            findings.append(Finding(name, reason, count))
        if adjacent:
            shifted = _shift(data, index, column, target, ends)
            if shifted:
                findings.append(Finding(name, shifted, count - 1))
    return tuple(findings)
