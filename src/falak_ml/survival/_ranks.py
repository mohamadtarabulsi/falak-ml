# SPDX-License-Identifier: SUL-1.0
"""Counts how often the row that goes first was given the higher risk."""

import numpy as np

from falak_ml.survival import _curves


def _lower(ranks: np.ndarray, counted: np.ndarray) -> np.ndarray:
    """Counts marked entries before each one that have a lower rank.

    Works on blocks of 1, 2, 4 and so on, like merge sort, so that n entries
    need about log n sorts instead of n squared comparisons.
    """
    found = np.zeros(len(ranks), np.int64)
    at, width, most = np.arange(len(ranks)), 1, 2 * (int(ranks.max()) + 1)
    while width < len(ranks):
        block, right = at // (2 * width), (at // width) % 2 == 1
        # With equal ranks the right half comes first and counts nothing.
        order = np.argsort(block * most + 2 * ranks + ~right)
        left = np.append(0, np.cumsum((counted & ~right)[order]))
        asked = np.flatnonzero(right[order])
        starts = block[order[asked]] * 2 * width
        found[order[asked]] += left[asked] - left[starts]
        width *= 2
    return found


def _same(ranks: np.ndarray, counted: np.ndarray) -> np.ndarray:
    """Counts marked entries before each one that have the same rank."""
    order = np.argsort(ranks, kind="stable")
    before = np.append(0, np.cumsum(counted[order]))[:-1]
    starts = np.searchsorted(ranks[order], ranks[order], "left")
    found = np.empty(len(ranks), np.int64)
    found[order] = before - before[starts]
    return found


def _later(times, risks, moments, asked) -> tuple[np.ndarray, np.ndarray]:
    """Counts rows after each moment with a lower risk and with the same.

    Args:
        times: Time of each row.
        risks: Risk of each row.
        moments: Time of each event.
        asked: Risk of each event.
    """
    counted = np.repeat([True, False], [len(times), len(moments)])
    # From late to early. A row at the moment of an event isn't after it.
    order = np.lexsort((counted, -np.concatenate([times, moments])))
    _, ranks = np.unique(np.concatenate([risks, asked]), return_inverse=True)
    ranks, counted = ranks.reshape(-1)[order], counted[order]
    found = np.empty((2, len(order)), np.int64)
    found[:, order] = _lower(ranks, counted), _same(ranks, counted)
    lower, same = found[:, len(times) :]
    return lower, same


def _after(times: np.ndarray, moments: np.ndarray) -> np.ndarray:
    """Counts the times after each moment."""
    return len(times) - np.searchsorted(np.sort(times), moments, "right")


def concordance(
    rows: np.ndarray, risk: np.ndarray, until: float = np.inf
) -> float:
    """Returns the share of pairs put in the right order, as Uno defined it.

    A pair counts if both rows were watched when the first of them had the
    event. Weights make up for pairs lost because observation ended early.
    Equal risks count half.

    Args:
        rows: Observed rows.
        risk: Predicted risk, higher for rows expected to go first.
        until: Latest event time to use.
    """
    ends, happened = rows[:, _curves.DURATION], rows[:, _curves.EVENT] > 0
    event = happened & (ends <= until)
    moments, asked = ends[event], risk[event]
    # A row that ended at the same moment without the event outlasted it.
    lasted = np.where(happened, ends, np.nextafter(ends, np.inf))
    lower, same = _later(lasted, risk, moments, asked)
    total = _after(lasted, moments)
    late = rows[:, _curves.ENTRY] >= 0
    if late.any():
        # Leave out rows that were not watched yet at that moment.
        coming = np.nextafter(rows[late, _curves.ENTRY], np.inf)
        unseen = _later(coming, risk[late], moments, asked)
        lower, same = lower - unseen[0], same - unseen[1]
        total = total - _after(coming, moments)
    weights = _curves.still_watched(rows, moments, before=True) ** -2.0
    pairs = weights @ total
    if not pairs > 0:
        return np.nan
    return float(weights @ (lower + same / 2) / pairs)
