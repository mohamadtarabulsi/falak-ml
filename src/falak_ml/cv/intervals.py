# SPDX-License-Identifier: SUL-1.0
"""Shared closed label intervals and the indexed test-interval union."""

import bisect
from collections import abc
import dataclasses
import datetime

from falak_ml.cv import disjoint

Clock = abc.Callable[[datetime.datetime], datetime.timedelta]
# Lists, arrays and columns of a table, but not a one-time iterator.
Times = abc.Collection[datetime.datetime]
Axis = tuple[datetime.timedelta, ...]
ZERO = datetime.timedelta()


def utc(value: datetime.datetime) -> datetime.datetime:
    """Converts an instant to UTC.

    Args:
        value: Timezone-aware input.

    Returns:
        The same instant in UTC.

    Raises:
        ValueError: The input is missing or timezone-naive.
    """
    if not isinstance(value, datetime.datetime) or value.utcoffset() is None:
        raise ValueError("Expected a timezone-aware timestamp")
    return value.astimezone(datetime.UTC)


def duration(value: datetime.timedelta) -> datetime.timedelta:
    """Checks a time width.

    Args:
        value: Width of an interval.

    Returns:
        The validated duration.

    Raises:
        ValueError: The width is negative or is not a timedelta.
    """
    if not isinstance(value, datetime.timedelta) or value < ZERO:
        raise ValueError("Expected a nonnegative time width")
    return value


def wall_time(when: datetime.datetime) -> datetime.timedelta:
    """Measures elapsed wall time on a continuous UTC clock.

    Args:
        when: Timezone-aware instant.

    Returns:
        Elapsed time since the Unix epoch, including market closures.

    Raises:
        TypeError: The supplied datetime is timezone-naive.
    """
    return when - datetime.datetime(1970, 1, 1, tzinfo=datetime.UTC)


@dataclasses.dataclass(frozen=True)
class LabelIntervals:
    """Original UTC instants and coordinates in a common elapsed-time clock.

    Attributes:
        timestamps: Decisions in original row order.
        label_ends: Corresponding inclusive outcome times.
        starts: Clock coordinates of the decisions.
        ends: Clock coordinates of the outcomes.
    """

    timestamps: tuple[datetime.datetime, ...]
    label_ends: tuple[datetime.datetime, ...]
    starts: Axis
    ends: Axis


def labels(
    timestamps: Times, *, label_ends: Times, clock: Clock = wall_time
) -> LabelIntervals:
    """Validates label intervals and evaluates the clock once per instant.

    The outcome is still in use at its recorded end. Two intervals that
    share an endpoint overlap, even when the clock maps distinct instants
    to the same coordinate during a market closure.

    Args:
        timestamps: Decision instants in original row order.
        label_ends: Times the corresponding outcomes become known.
        clock: Nondecreasing UTC-to-elapsed-time mapping, e.g. session time.

    Returns:
        Label intervals in original order.

    Raises:
        ValueError: Missing, reversed or inconsistent times or invalid clock.
    """
    if (
        len(timestamps) == 0
        or label_ends is None
        or len(timestamps) != len(label_ends)
    ):
        raise ValueError("Each row needs a timestamp and a label end")
    times = tuple(map(utc, timestamps))
    ends = tuple(map(utc, label_ends))
    if any(end < start for start, end in zip(times, ends)):
        raise ValueError("A label ends before its decision")
    coords = {t: clock(t) for t in sorted(set(times).union(ends))}
    values = list(coords.values())
    if not all(isinstance(v, datetime.timedelta) for v in values):
        raise ValueError("Clock must return timedeltas")
    if any(a > b for a, b in zip(values, values[1:])):
        raise ValueError("Clock must be nondecreasing")
    return LabelIntervals(
        times,
        ends,
        tuple(coords[t] for t in times),
        tuple(coords[t] for t in ends),
    )


@dataclasses.dataclass(frozen=True)
class Bands:
    """Symmetric purge around tests and forward embargo from label ends.

    Both exclusions start from the unpadded interval. Their larger width
    determines the last excluded decision after a test label.

    Attributes:
        purge: Extra width on both sides of each test interval.
        embargo: Width of the exclusion after each test interval.

    Raises:
        ValueError: Either width is negative or is not a timedelta.
    """

    purge: datetime.timedelta = ZERO
    embargo: datetime.timedelta = ZERO

    def __post_init__(self) -> None:
        duration(self.purge)
        duration(self.embargo)


class IntervalSweepPurge:
    """Indexes a union of test intervals for logarithmic-time overlap checks."""

    def __init__(
        self,
        data: LabelIntervals,
        test_indices: abc.Iterable[int],
        bands: Bands,
    ) -> None:
        """Merges only intersecting intervals, preserving gaps inside a fold.

        Args:
            data: Full set of label intervals.
            test_indices: Held-out rows.
            bands: Exclusion widths on the same clock as the intervals.

        Raises:
            TypeError: An index is nonintegral or Boolean.
            ValueError: The test set is empty or an index is negative.
            IndexError: A row exceeds the available data.
        """
        self._bands = bands
        self._left: list[datetime.timedelta] = []
        self._right: list[datetime.timedelta] = []
        rows = map(disjoint.row_index, test_indices)
        for row in sorted(rows, key=data.starts.__getitem__):
            start, end = data.starts[row], data.ends[row]
            if self._right and start <= self._right[-1]:
                self._right[-1] = max(end, self._right[-1])
            else:
                self._left.append(start)
                self._right.append(end)
        if not self._left:
            raise ValueError("Empty test set")

    def verdict(
        self, start: datetime.timedelta, end: datetime.timedelta
    ) -> str | None:
        """Classifies a training interval. Purges take priority.

        Args:
            start: Candidate decision on the test clock.
            end: Inclusive end on the same clock.

        Returns:
            'purge' for overlap with a padded test interval, 'embargo' for
            a decision inside its forward embargo, otherwise None.
        """
        # Merged intervals have increasing ends. If the last test that
        # starts in time ends too early, all earlier tests do too.
        upper = bisect.bisect_right(self._left, end + self._bands.purge)
        if upper and start - self._right[upper - 1] <= self._bands.purge:
            return "purge"
        lower = bisect.bisect_left(self._right, start)
        if lower and start - self._right[lower - 1] <= self._bands.embargo:
            return "embargo"
        return None
