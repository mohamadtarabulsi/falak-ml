# SPDX-License-Identifier: SUL-1.0
"""Validates monitoring inputs and summarizes their marginal distributions."""

import dataclasses
import datetime

import numpy as np
from numpy import typing as npt

from falak_ml import _arrays
from falak_ml import dataset
from falak_ml.cv import intervals
from falak_ml.cv import lookahead

_Array = npt.NDArray[np.float64]


@dataclasses.dataclass(frozen=True)
class Distribution:
    """Stores ranks just before and at each sampled order statistic.

    Attributes:
        count: Size of the reference sample.
        knots: Distinct sampled values in ascending order.
        ranks: Counts below each knot followed by counts at or below each.
    """

    count: int
    knots: tuple[float, ...]
    ranks: tuple[int, ...]

    def distance(self, values: _Array) -> float:
        """Estimates the two-sample Kolmogorov–Smirnov distance.

        Args:
            values: Nonempty, finite batch of observations.

        Returns:
            Largest absolute difference in observed cumulative proportions
            on either side of each knot.
        """
        # Compare exact counts before division, including at threshold ties.
        observed = _ranks(np.sort(values), self.knots)
        count = len(values)
        gap = max(
            abs(old * count - new * self.count)
            for old, new in zip(self.ranks, observed)
        )
        return gap / (self.count * count)


def _ranks(ordered: _Array, knots: tuple[float, ...]) -> tuple[int, ...]:
    # Checking both sides catches movement off a constant reference value
    # in either direction, even if the new batch has no ties.
    return tuple(
        int(index)
        for side in ("left", "right")
        for index in np.searchsorted(ordered, knots, side=side)
    )


def summarize(values: _Array) -> Distribution:
    """Keeps all distinct values if possible, else samples 101 ranks.

    Args:
        values: Nonempty, finite reference sample.

    Returns:
        Reference values and their empirical ranks.
    """
    ordered = np.sort(values)
    # Uniform rank sampling can skip a rare category even in a feature
    # with only three possible values. Keep every jump when they all fit.
    changes = ordered[1:] != ordered[:-1]
    if np.count_nonzero(changes) < 101:
        knots = (float(ordered[0]), *ordered[1:][changes].tolist())
    else:
        indices = np.arange(101) * (len(ordered) - 1) // 100
        knots = tuple(np.unique(ordered[indices]).tolist())
    return Distribution(len(values), knots, _ranks(ordered, knots))


def validate(
    data: dataset.Dataset,
) -> tuple[_Array, tuple[datetime.datetime, ...]]:
    """Checks a batch without reading any unresolved target values.

    Args:
        data: Ordered observations with optional outcomes.

    Returns:
        Feature matrix and label ends normalized to UTC.

    Raises:
        ValueError: Invalid schema, shape, features or timestamps.
    """
    lookahead.check_availability(
        data.decision_times, available_at=data.available_at
    )
    times = tuple(map(intervals.utc, data.decision_times))
    if times != tuple(sorted(times)):
        raise ValueError("Decisions must be in chronological order")
    names = dataset.column_names(data.features)
    if data.target is not None:
        dataset.column_names((data.target,))
    reserved = {"decision_time", "available_at", "label_end"}
    if not names or any(
        name in reserved or name == data.target for name in names
    ):
        raise ValueError("Use distinct feature names separate from the target")
    values = _arrays.numeric(data.x, (len(times), len(names)), "features")
    dataset.validate_schema(data)
    if data.y is None:
        if data.target is not None or data.label_ends:
            raise ValueError("Unlabeled data must omit target and label ends")
        return values, ()
    if (
        not data.target
        or data.target in reserved
        or data.y.shape != (len(times),)
    ):
        raise ValueError("Expected one outcome per decision and a target name")
    return (
        values,
        intervals.labels(times, label_ends=data.label_ends).label_ends,
    )
