# SPDX-License-Identifier: SUL-1.0
"""Inductive Venn–Abers probability intervals for binary outcomes.

Fit two isotonic regressions, each with one copy of the query. Assign it a
negative label in one fit and a positive label in the other. Tied scores
share a group, including a query that matches a calibration score.
"""

import bisect
import collections.abc
import decimal
import numbers
import typing

from falak_ml.conformal import online_aci

Interval = tuple[decimal.Decimal, decimal.Decimal, decimal.Decimal]
_Group = tuple[int, int]


def binary_label(label: int) -> int:
    """Validates one binary calibration outcome.

    Args:
        label: Integer outcome.

    Returns:
        The validated label.

    Raises:
        ValueError: The label is not a binary integer.
    """
    if (
        isinstance(label, bool)
        or not isinstance(label, numbers.Integral)
        or label not in (0, 1)
    ):
        raise ValueError("Expected integer labels in {0, 1}")
    return int(label)


def _isotonic(
    groups: tuple[_Group, ...], position: int, label: int
) -> decimal.Decimal:
    # Even positions are gaps. Odd positions share an existing score.
    index, tied = divmod(position, 2)
    data = list(groups)
    if tied:
        successes, total = data[index]
        data[index] = successes + label, total + 1
    else:
        data.insert(index, (label, 1))
    stack: list[tuple[int, int, bool]] = []
    for current, (successes, total) in enumerate(data):
        query = current == index
        # Compare rates by cross multiplication to avoid rounding at ties.
        while stack and stack[-1][0] * total > successes * stack[-1][1]:
            left_successes, left_total, left_query = stack.pop()
            successes += left_successes
            total += left_total
            query |= left_query
        stack.append((successes, total, query))
    successes, total, _ = next(block for block in stack if block[2])
    return decimal.Decimal(successes) / total


def _interval(groups: tuple[_Group, ...], position: int) -> Interval:
    lower = _isotonic(groups, position, 0)
    upper = _isotonic(groups, position, 1)
    return lower, upper, upper / (1 - lower + upper)


class VennAbersCalibrator:
    """Stores exact binary probability intervals for one calibration sample.

    Small samples use a lookup table for score ties and the gaps between
    scores. Larger samples retain every score and compute intervals on demand.
    """

    def __init__(self, max_grid: int = 256) -> None:
        """Initializes an unfitted calibrator.

        Args:
            max_grid: Largest number of distinct scores to precompute.

        Raises:
            ValueError: The limit is not a nonnegative integer.
        """
        if (
            isinstance(max_grid, bool)
            or not isinstance(max_grid, int)
            or max_grid < 0
        ):
            raise ValueError("Invalid table size limit")
        self._max_grid = max_grid
        self._scores: tuple[decimal.Decimal, ...] = ()
        self._groups: tuple[_Group, ...] = ()
        self._lookup: tuple[Interval, ...] = ()
        self._count = 0

    @property
    def fitted(self) -> bool:
        """Returns whether a calibration sample has been fitted."""
        return self._count > 0

    @property
    def n_calibration(self) -> int:
        """Returns the calibration sample size, counting repeated scores."""
        return self._count

    def fit(
        self,
        scores: collections.abc.Sequence[online_aci.Number],
        labels: collections.abc.Sequence[int],
    ) -> typing.Self:
        """Groups calibration labels by score.

        Args:
            scores: Finite scores where larger values favor class one.
            labels: Corresponding binary outcomes.

        Returns:
            This fitted calibrator.

        Raises:
            ValueError: Empty or unaligned data, non-finite score or bad label.
            TypeError: Unsupported score type.
        """
        if len(scores) < 1 or len(scores) != len(labels):
            raise ValueError("Expected aligned nonempty calibration data")
        counts: dict[decimal.Decimal, _Group] = {}
        for score, label in zip(scores, labels, strict=True):
            value = online_aci.as_decimal(score)
            positive, total = counts.get(value, (0, 0))
            counts[value] = (positive + binary_label(label), total + 1)
        knots = tuple(sorted(counts))
        groups = tuple(counts[knot] for knot in knots)
        lookup = ()
        if len(groups) <= self._max_grid:
            lookup = tuple(
                _interval(groups, index) for index in range(2 * len(groups) + 1)
            )
        self._scores, self._groups = knots, groups
        self._lookup = lookup
        self._count = len(scores)
        return self

    def predict_interval(self, score: online_aci.Number) -> Interval:
        """Finds both hypothetical probabilities and the log-loss merge.

        Args:
            score: Test score on the calibration scale.

        Returns:
            The probability given a hypothetical zero, that given a one,
            and the merged estimate p1 / (1 - p0 + p1).

        Raises:
            RuntimeError: Called before fitting.
            ValueError: Invalid or non-finite score.
            TypeError: Unsupported score type.
        """
        if not self.fitted:
            raise RuntimeError("Fit the calibrator first")
        value = online_aci.as_decimal(score)
        index = bisect.bisect_left(self._scores, value)
        tied = index < len(self._scores) and self._scores[index] == value
        position = 2 * index + int(tied)
        if self._lookup:
            return self._lookup[position]
        return _interval(self._groups, position)
