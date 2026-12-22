# SPDX-License-Identifier: SUL-1.0
"""Counts who was still being watched and turns the counts into curves.

Rows are stored as a matrix with one line per customer or machine: the time
at which it came under observation, the time at which observation ended and
whether the event ended it. Rows watched from the start enter at -1, so that
events at time zero count.
"""

import typing

import numpy as np

ENTRY, DURATION, EVENT = range(3)
WATCHED = -1.0
# With late entries, a curve must not end because one of the first few rows
# under observation had the event.
_FEWEST = 10


class Steps(typing.NamedTuple):
    """Distinct event times with the events and the rows still at risk."""

    times: np.ndarray
    events: np.ndarray
    exposed: np.ndarray


def _exposed(rows: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Counts rows that entered before each time and lasted at least to it."""
    ends = np.sort(rows[:, DURATION])
    lasted = len(ends) - np.searchsorted(ends, times, side="left")
    entries = np.sort(rows[:, ENTRY])
    return lasted - (len(entries) - np.searchsorted(entries, times, "left"))


def early(rows: np.ndarray, exposed: np.ndarray) -> np.ndarray:
    """Marks times before enough rows with a late entry are watched."""
    if (rows[:, ENTRY] < 0).sum() >= _FEWEST or exposed.size == 0:
        return np.zeros(len(exposed), bool)
    enough = exposed >= min(_FEWEST, exposed.max())
    return np.arange(len(exposed)) < enough.argmax()


def steps(rows: np.ndarray) -> Steps:
    """Lists every time at which the event happened."""
    happened = rows[rows[:, EVENT] > 0, DURATION]
    times, events = np.unique(happened, return_counts=True)
    exposed = _exposed(rows, times)
    kept = ~early(rows, exposed)
    return Steps(times[kept], events[kept], exposed[kept])


def lookup(
    times: np.ndarray, values: np.ndarray, asked: np.ndarray, start: float
) -> np.ndarray:
    """Reads a step function that keeps its value until the next time."""
    return np.append(start, values)[np.searchsorted(times, asked, "right")]


def kaplan_meier(rows: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Returns the share for which the event has not happened by each time."""
    found = steps(rows)
    survival = np.cumprod(1 - found.events / found.exposed)
    return lookup(found.times, survival, times, 1.0)


def still_watched(rows: np.ndarray, times: np.ndarray, *, before: bool):
    """Returns the chance of still being watched, apart from the event.

    Counts every end of observation without the event as the outcome. An
    event at the same moment comes first, so that row is no longer at risk.

    Args:
        rows: Observed rows.
        times: Times to look up.
        before: Whether to leave out ends at exactly the given times.
    """
    ended = rows[rows[:, EVENT] == 0, DURATION]
    moments, ends = np.unique(ended, return_counts=True)
    happened = np.sort(rows[rows[:, EVENT] > 0, DURATION])
    tied = np.searchsorted(happened, moments, "right") - np.searchsorted(
        happened, moments, "left"
    )
    exposed = _exposed(rows, moments) - tied
    chance = np.cumprod(1 - ends / exposed)
    side = "left" if before else "right"
    return np.append(1.0, chance)[np.searchsorted(moments, times, side)]


def interpolate(
    times: np.ndarray, curves: np.ndarray, asked: np.ndarray
) -> np.ndarray:
    """Reads one time per row from curves that start at one."""
    grid = np.append(0.0, times)
    at = np.clip(np.searchsorted(grid, asked, "right") - 1, 0, len(times) - 1)
    share = np.clip((asked - grid[at]) / (grid[at + 1] - grid[at]), 0, 1)
    row = np.arange(len(curves))
    left = np.where(at > 0, curves[row, at - 1], 1.0)
    return left + share * (curves[row, at] - left)


def typical(times: np.ndarray, curves: np.ndarray, begun: np.ndarray):
    """Returns the time after which half of the rows still running are left.

    Args:
        times: Times of the curves.
        curves: Curves that start at one.
        begun: How long each row has run, or nan if it has ended.

    Returns:
        The median time from now, which is nan if it lies beyond the curve,
        and otherwise nan with the time from now at which the curve ends.
    """
    known = interpolate(times, curves, np.nan_to_num(begun))
    below = curves <= known[:, None] / 2
    first = times[below.argmax(axis=1)]
    reached = below.any(axis=1)
    left = np.where(reached, np.maximum(first - begun, 0), np.nan)
    limit = np.where(reached, np.nan, np.maximum(times[-1] - begun, 0))
    return left, limit


def chance_left(
    times: np.ndarray, curves: np.ndarray, begun: np.ndarray, within: float
) -> np.ndarray:
    """Returns the chance of the event soon, given none so far.

    Rows that have ended, or that would run beyond the curve, get nan.
    """
    now = np.nan_to_num(begun)
    known = interpolate(times, curves, now)
    later = interpolate(times, curves, now + within)
    chance = 1 - later / np.maximum(known, 1e-12)
    return np.where(begun + within <= times[-1], chance, np.nan)
