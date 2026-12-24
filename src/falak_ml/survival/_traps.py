# SPDX-License-Identifier: SUL-1.0
"""Finds columns and dates that make a model look better than it is."""

from collections import abc
import itertools
import warnings

import numpy as np
import pandas as pd
from scipy import stats

from falak_ml.forecast import _input_leaks
from falak_ml.survival import _clocks
from falak_ml.survival import _curves
from falak_ml.survival import _reading
from falak_ml.tables import _answers
from falak_ml.tables import _columns
from falak_ml.tables import _encoding
from falak_ml.tables import _late
from falak_ml.tables import _table_leaks

_RARE = 0.01
_CHANCE = 1e-6
_CLOSE = 0.9
_FEWEST = 20
_MISSED = 10
_HAPPENED = _answers.Answers("binary", "log_loss")
ADVICE = (
    "Use only what was known when the time started to count. Leave a column "
    'out by giving it the role "ignored".'
)


def _filled_late(frame: pd.DataFrame, event: np.ndarray) -> dict[str, str]:
    """Finds columns filled in only for one of the two groups of rows."""
    found = {}
    for name in frame if 0 < event.sum() < len(event) else ():
        filled = ~_reading.blank(frame[name]).to_numpy(bool)
        shares = [filled[group].mean() for group in (event, ~event)]
        table = [
            [(filled & group).sum(), (~filled & group).sum()]
            for group in (event, ~event)
        ]
        if min(shares) > _RARE or stats.fisher_exact(table)[1] > _CHANCE:
            continue
        when = "once it has happened" if shares[0] > shares[1] else "until then"
        found[name] = f"{name!r} is filled in only {when}."
    return found


def _left_open(
    inputs: pd.DataFrame,
    columns: abc.Sequence[_columns.Column],
    event: np.ndarray,
) -> dict[str, float]:
    """Returns how much each input leaves open about whether it happened."""
    if event.all():
        return {}
    encoded = _encoding.Encoder(columns).fit(inputs).transform(inputs)
    return _table_leaks.shares(encoded, event.astype(int), _HAPPENED)


def _asked(
    inputs: pd.DataFrame,
    columns: abc.Sequence[_columns.Column],
    event: np.ndarray,
    left: dict[str, float],
) -> dict[str, str]:
    """Finds inputs that may only say so much because they came later."""
    if event.all():
        return {}
    found = _late.find(
        inputs,
        columns,
        event.astype(int),
        _HAPPENED,
        "whether it has happened",
        ("it hasn't happened yet", "it has happened"),
    )
    first = _late.alone(left)
    if first is not None and first in inputs:
        found.setdefault(
            first, "says far more than any other column on whether it happened"
        )
    return {name: f"{name!r} {why}." for name, why in found.items()}


def _follows(values: pd.Series, rows: np.ndarray) -> bool:
    """Tells whether values rise or fall with the time until the event."""
    known = values.notna().to_numpy() & (rows[:, _curves.EVENT] > 0)
    given, ends = values[known], rows[known, _curves.DURATION]
    if known.sum() < _FEWEST or given.nunique() < 2 or np.ptp(ends) == 0:
        return False
    return abs(stats.spearmanr(given, ends).statistic) > _CLOSE


def _copies(
    frame: pd.DataFrame, dates: dict[str, pd.Series], rows: np.ndarray
) -> dict[str, str]:
    """Finds columns that hold the time until the event in another form."""
    found = {
        name: f"{name!r} almost gives the time at which it happened."
        for name in frame.select_dtypes("number")
        if _follows(frame[name], rows)
    }
    for one, other in itertools.combinations(dates, 2):
        if _follows((dates[one] - dates[other]).dt.total_seconds(), rows):
            found[one] = (
                f"The time between {other!r} and {one!r} almost gives the "
                "time at which it happened."
            )
    return found


def _certain(
    inputs: pd.DataFrame,
    columns: abc.Sequence[_columns.Column],
    rows: np.ndarray,
    starts: pd.Series | None,
    left: dict[str, float],
) -> dict[str, str]:
    """Describes inputs that nearly tell when or whether it happened."""
    used = [column.name for column in columns if column.role != "ignored"]
    dates = {
        column.name: _columns.read(column, inputs[column.name])
        for column in columns
        if column.role == "date"
    }
    if starts is not None:
        dates[starts.name] = starts
    told = {
        name: f"{name!r} almost says on its own whether it has happened."
        for name in _table_leaks.telling(left)
    }
    late = _filled_late(inputs[used], rows[:, _curves.EVENT] > 0)
    return told | _copies(inputs[used], dates, rows) | late


def find(
    inputs: pd.DataFrame,
    columns: abc.Sequence[_columns.Column],
    rows: np.ndarray,
    starts: pd.Series | None = None,
) -> list[str]:
    """Describes inputs that were filled in after the fact.

    Args:
        inputs: Input columns as the user gave them.
        columns: How the models read each input.
        rows: Observed rows.
        starts: Date at which each row started, if known.
    """
    left = _left_open(inputs, columns, rows[:, _curves.EVENT] > 0)
    return list(_certain(inputs, columns, rows, starts, left).values())


def check_inputs(
    inputs: pd.DataFrame,
    columns: abc.Sequence[_columns.Column],
    rows: np.ndarray,
    starts: pd.Series | None,
) -> tuple[str, ...]:
    """Warns about inputs that were filled in after the fact.

    Returns:
        A sentence on each of them, and on those that only may have been.
    """
    event = rows[:, _curves.EVENT] > 0
    left = _left_open(inputs, columns, event)
    found = _certain(inputs, columns, rows, starts, left)
    if found:
        warnings.warn(
            " ".join([*found.values(), ADVICE]),
            _input_leaks.LeakageWarning,
            stacklevel=3,
        )
    return tuple((_asked(inputs, columns, event, left) | found).values())


def check_start(
    clock: _clocks.Dates, frame: pd.DataFrame, rows: np.ndarray
) -> None:
    """Warns if nothing happened for too long after the first rows began.

    Files often list everyone who was there when recording began and nobody
    who had left before. The survivors then look safer than they are.
    """
    starts = clock.dates(frame, clock.start)
    event = rows[:, _curves.EVENT] > 0
    lasted = pd.to_timedelta(rows[:, _curves.DURATION], unit="D")
    first = (starts + lasted * _clocks.UNITS[clock.unit])[event].min()
    before = np.minimum(
        clock.between(starts, pd.Series(first, index=starts.index)),
        rows[:, _curves.DURATION],
    )
    found = _curves.steps(rows)
    rates = np.cumsum(found.events / found.exposed)
    expected = _curves.lookup(found.times, rates, before, 0.0).sum()
    if expected < _MISSED:
        return
    warnings.warn(
        f"Nothing happened before {first:%Y-%m-%d}, although "
        f"{(starts < first).sum():,} rows had started and about "
        f"{expected:,.0f} of them should have ended by then. Rows that ended "
        "earlier are probably missing from the file. Pass entry with the date "
        "on which recording began.",
        UserWarning,
        stacklevel=3,
    )
