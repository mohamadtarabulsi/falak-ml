# SPDX-License-Identifier: SUL-1.0
"""Divides a time limit among models."""

from collections import abc
import math
import time


class OutOfTime(RuntimeError):
    """Raised by a model that would run past its share of the time."""


class Budget:
    """Tracks how many seconds are left, without end if there is no limit."""

    def __init__(self, seconds: float | None):
        self._end = math.inf if seconds is None else time.monotonic() + seconds

    def left(self) -> float:
        """Returns the seconds left, which can be negative."""
        return self._end - time.monotonic()

    def share(self, waiting: int) -> float:
        """Gives a model half of the time, or all of it if none waits."""
        return self.left() / 2 if waiting else self.left()

    def hold(self, seconds: float) -> None:
        """Sets time aside for a step after the last model."""
        self._end -= seconds

    def fitting(self, needed: abc.Mapping[str, float], width: int) -> set[str]:
        """Names the last fits that end in time, starting with the shortest.

        Args:
            needed: Seconds that each fit takes.
            width: Fits that run at once.
        """
        left, spent, chosen = self.left(), 0.0, set()
        for name, seconds in sorted(needed.items(), key=lambda item: item[1]):
            spent += seconds
            if max(seconds, spent / width) > left:
                break
            chosen.add(name)
        return chosen

    def part(self, share: float) -> "Budget":
        """Starts a smaller budget for a step before the models."""
        left = self.left()
        return Budget(None if math.isinf(left) else left * share)
