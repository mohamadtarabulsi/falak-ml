# SPDX-License-Identifier: SUL-1.0
"""Warns where a test would know more than recommendations can in real use."""

from collections import abc
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from falak_ml.forecast import _input_leaks
from falak_ml.recommend import _context
from falak_ml.recommend import _log

# Part of all events that share one moment, and how far ahead that moment is
# of the next one. In five public datasets the busiest moment had under 0.1%.
_SHARE = 0.2
_AHEAD = 5
# Honest columns in six public datasets reached 0.34, and total sales that
# include the test 0.55 to 0.95.
_CLOSE = 0.5
_FEWEST = 50
_PERFECT = 0.9


def _warn(text: str) -> None:
    warnings.warn(text, _input_leaks.LeakageWarning, stacklevel=2)


def check_times(log: _log.Log) -> None:
    """Warns if many events carry the time at which they were loaded."""
    times, counts = np.unique(log.time, return_counts=True)
    busiest = counts.argmax()
    others = np.delete(counts, busiest).max(initial=0)
    share = counts[busiest] / len(log)
    if others and share >= _SHARE and counts[busiest] > _AHEAD * others:
        _warn(
            f"{share:.0%} of the events have the same time, "
            f"{log.moment(times[busiest])}. If that is when they were loaded "
            "and not when they happened, the test mixes up earlier and later "
            "events. Pass the column with the real time as time"
        )


def _chosen(log: _log.Log) -> np.ndarray:
    """Counts how often each item was chosen."""
    rows = log.value > 0
    return np.bincount(log.item[rows], minlength=log.shape[1])


def _surprise(values: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Removes from ranks what the ranks of known numbers explain."""
    ranks = stats.rankdata(values)
    return ranks - known @ np.linalg.lstsq(known, ranks, rcond=None)[0]


def _follows(
    column: np.ndarray, earlier: list[np.ndarray], later: np.ndarray
) -> float:
    """Compares a column with later choices, as a rank correlation.

    What earlier choices explain is left out of both.
    """
    rows = np.flatnonzero((earlier[0] > 0) & np.isfinite(column))
    if len(rows) < _FEWEST:
        return 0.0
    ranks = [stats.rankdata(counts[rows]) for counts in earlier]
    known = np.column_stack([np.ones(len(rows)), *ranks])
    mine = _surprise(column[rows], known)
    theirs = _surprise(later[rows], known)
    size = np.sqrt((mine @ mine) * (theirs @ theirs))
    return float(mine @ theirs / size) if size > 1e-6 else 0.0


def check_items(log: _log.Log, items: pd.DataFrame) -> None:
    """Warns about item columns that follow later choices too closely.

    Args:
        log: All events. The latest part stands for the future.
        items: Table with one row per item.
    """
    start, recent, latest = log.time[
        [int(len(log) * share) for share in (0.8, 0.72, 0.784)]
    ]
    before = log.before(start)
    if len(before) == 0:
        return
    later = _chosen(log.since(start))
    earlier = [
        _chosen(before),
        _chosen(before.since(recent)),
        _chosen(before.since(latest)),
    ]
    numbers = items.select_dtypes("number")
    for name in numbers:
        column = numbers[name].to_numpy(float, na_value=np.nan)
        if _follows(column, earlier, later) > _CLOSE:
            _warn(
                f"The item column {name!r} follows the choices made from "
                f"{log.moment(start)} on more closely than earlier events "
                "can explain. If it was counted later, any test is too good. "
                "Use its values from before that date or leave it out"
            )


def check_picks(
    context: _context.Context, name: str, items: np.ndarray
) -> None:
    """Warns if the user's code names items that don't exist yet."""
    if len(context.items.columns):
        # New items can come from the item table.
        return
    unseen = items[context.seen.getnnz(axis=0)[items] == 0]
    if unseen.size:
        first = context.log.items[unseen].tolist()[0]
        _warn(
            f"{name} suggested {first!r} before any event had it, so it has "
            "seen later events. Use only the events that it receives"
        )


def check_scores(board: pd.DataFrame, own: abc.Collection[str]) -> None:
    """Warns if the user's code finds almost everything chosen later."""
    for row in board.itertuples():
        if row.model in own and row.ndcg > _PERFECT:
            _warn(
                f"{row.model} listed nearly everything that customers chose "
                f"later (NDCG {row.ndcg:.2f}). Check that it uses only the "
                "events that it receives"
            )
