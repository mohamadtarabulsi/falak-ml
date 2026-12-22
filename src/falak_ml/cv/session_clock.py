# SPDX-License-Identifier: SUL-1.0
"""Clock adapters for caller-supplied trading schedules."""

import bisect
from collections import abc
import datetime

from falak_ml.cv import intervals


class SessionClock:
    """Maps instants to cumulative open time or fractional sessions.

    Build once from a complete ordered schedule covering all observations.
    Gaps contribute zero, so a close and the following open share a clock
    coordinate. In session mode every session contributes one day of clock
    time, including short sessions. In elapsed mode a short day contributes
    only its actual open duration.

    Args:
        sessions: Chronological pairs of aware opening and closing times.
        by_session: Use one day of clock time for each session.

    Raises:
        ValueError: Missing, reversed, overlapping or timezone-naive sessions.
    """

    def __init__(
        self,
        sessions: abc.Iterable[tuple[datetime.datetime, datetime.datetime]],
        *,
        by_session: bool = False,
    ) -> None:
        self._opens = []
        self._closes = []
        self._elapsed = [intervals.ZERO]
        self._by_session = by_session
        for start, end in sessions:
            start, end = intervals.utc(start), intervals.utc(end)
            if start >= end or (self._closes and start < self._closes[-1]):
                raise ValueError("Sessions must be ordered and nonoverlapping")
            self._opens.append(start)
            self._closes.append(end)
            width = datetime.timedelta(days=1) if by_session else end - start
            self._elapsed.append(self._elapsed[-1] + width)
        if not self._opens:
            raise ValueError("Supply a nonempty schedule")

    def __call__(self, when: datetime.datetime) -> datetime.timedelta:
        """Measures open time from the first scheduled opening.

        Args:
            when: A timezone-aware instant within the schedule's span.

        Returns:
            Elapsed trading time, constant between a close and the next
            open. In session mode, a full trading day counts as 24 hours.

        Raises:
            ValueError: The instant is naive or outside the schedule.
        """
        when = intervals.utc(when)
        if not self._opens[0] <= when <= self._closes[-1]:
            raise ValueError("Schedule does not cover this instant")
        index = bisect.bisect_right(self._opens, when) - 1
        since = min(when, self._closes[index]) - self._opens[index]
        if self._by_session:
            width = self._closes[index] - self._opens[index]
            since = datetime.timedelta(days=1) * (since / width)
        return self._elapsed[index] + since
