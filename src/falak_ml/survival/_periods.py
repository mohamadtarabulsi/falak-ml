# SPDX-License-Identifier: SUL-1.0
"""Cuts time into periods with about equally many events."""

import typing

import numpy as np

from falak_ml.survival import _curves


class Pairs(typing.NamedTuple):
    """One line per row and period in which the row was watched.

    Attributes:
        row: Position of the row.
        period: Position of the period.
        happened: Whether the event happened in that period.
        share: Part of the period that was watched, by the usual chance of
            the event. It is one for periods in which the event happened.
    """

    row: np.ndarray
    period: np.ndarray
    happened: np.ndarray
    share: np.ndarray


class Periods:
    """Splits time at quantiles of the event times.

    Within a period, the chance of the event is spread over time in the same
    way as for all training rows together. With few distinct times, such as
    whole months, every time is its own period and nothing is approximated.
    """

    def __init__(self, rows: np.ndarray, most: int):
        found = _curves.steps(rows)
        self._times = found.times
        self._hazard = np.cumsum(found.events / found.exposed)
        ends = np.arange(len(found.times))
        if len(ends) > most:
            reached = np.cumsum(found.events) / found.events.sum()
            marks = np.arange(1, most + 1) / most
            ends = np.unique(np.searchsorted(reached, marks - 1e-12))
        self.ends = found.times[ends]
        self._levels = np.append(0.0, self._hazard[ends])

    def _position(self, times: np.ndarray) -> np.ndarray:
        """Maps times to a scale that rises by one per period."""
        level = _curves.lookup(self._times, self._hazard, times, 0.0)
        return np.interp(level, self._levels, np.arange(len(self._levels)))

    def expand(self, rows: np.ndarray) -> Pairs:
        """Lists the periods in which each row was watched."""
        start = self._position(rows[:, _curves.ENTRY])
        stop = self._position(rows[:, _curves.DURATION])
        event = rows[:, _curves.EVENT] > 0
        # A row whose event is the only evidence before enough rows were
        # watched has no period.
        event &= stop > 0
        first = np.floor(start).astype(int)
        last = np.ceil(stop - 1e-9).astype(int)
        counts = np.maximum(last - first, 0)
        row = np.repeat(np.arange(len(rows)), counts)
        begins = np.repeat(np.cumsum(counts) - counts, counts)
        period = np.arange(len(row)) - begins + first[row]
        share = np.minimum(stop[row], period + 1) - np.maximum(
            start[row], period
        )
        happened = event[row] & (period == last[row] - 1)
        share = np.where(happened, 1.0, share)
        kept = share > 1e-9
        return Pairs(row[kept], period[kept], happened[kept], share[kept])

    def survival(self, chances: np.ndarray, times: np.ndarray) -> np.ndarray:
        """Turns the chance of the event in each period into curves.

        Args:
            chances: Chance per row and period, given that it hasn't happened
                before.
            times: Times at which to read the curves.
        """
        chances = np.minimum(np.asarray(chances, float), 1 - 1e-12)
        kept = np.log1p(-chances)
        total = np.cumsum(kept, axis=1)
        total = np.hstack([np.zeros((len(total), 1)), total])
        position = self._position(times)
        whole = np.minimum(position.astype(int), total.shape[1] - 2)
        part = position - whole
        return np.exp(total[:, whole] * (1 - part) + total[:, whole + 1] * part)
