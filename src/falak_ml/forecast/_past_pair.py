# SPDX-License-Identifier: SUL-1.0
"""Reads forecasts and outcomes that come in two tables."""

from collections import abc
import dataclasses

import pandas as pd

from falak_ml.forecast import _past_columns
from falak_ml.forecast import _past_combine
from falak_ml.forecast import _past_dates
from falak_ml.forecast import _past_faults
from falak_ml.forecast import _past_rows
from falak_ml.forecast import _past_subject
from falak_ml.forecast import _past_twice
from falak_ml.forecast._past_words import listed

_FORECASTS = "the forecasts"
_ACTUALS = "the actuals"
# Share of the labels that two columns have in common if both name items.
_ALIKE = 0.5


def _has(frame: pd.DataFrame, name: str | abc.Sequence[str]) -> bool:
    names = [name] if isinstance(name, str) else name
    return set(names).issubset(frame.columns)


def _sides(frame, other, chosen):
    """Splits the chosen names between the table of forecasts and the other."""
    second = {
        key: name
        for key, name in chosen.items()
        if key == "actual"
        or key in ("date", "item", "price")
        and _has(other, name)
    }
    first = {
        key: name
        for key, name in chosen.items()
        if key not in second or key != "actual" and _has(frame, name)
    }
    return first, second


def _named(table, reference) -> _past_columns.Columns:
    """Finds a column with an unknown name by the items of the other table.

    Args:
        table: A table and its columns.
        reference: The other table and its columns.

    Returns:
        The columns of the table, with an item if just one column fits.
    """
    (frame, found), (other, truth) = table, reference
    if found.items or len(truth.items) != 1:
        return found
    theirs = set(_past_columns.labels(other, truth.items))
    fits = []
    for name in frame.columns.difference(found.used(), sort=False):
        labels = set(_past_columns.labels(frame, (name,)))
        both = len(labels & theirs)
        if both >= _ALIKE * max(len(labels), len(theirs)):
            fits.append(name)
    items = tuple(fits) if len(fits) == 1 else ()
    return dataclasses.replace(found, items=items)


def _shared(
    first: tuple[str, ...], second: tuple[str, ...]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Pairs the item columns of two tables by their names.

    Forecasts without an item are for the total of all actuals.
    """
    if len(first) == len(second) == 1:
        return first, second
    names = {_past_subject.plain(name): name for name in second}
    both = [name for name in first if _past_subject.plain(name) in names]
    if not both and first:
        ours, theirs = (listed(side) or "nothing" for side in (first, second))
        raise ValueError(
            "Can't pair the items of the two tables. Give their column the "
            f"same name in both, or name it with item=. Found {ours} in the "
            f"forecasts and {theirs} in the actuals"
        )
    return tuple(both), tuple(names[_past_subject.plain(name)] for name in both)


def _whole(table, frame, extra: list[str], notes) -> pd.DataFrame:
    """Checks forecasts with item columns that the outcomes don't have.

    Args:
        table: Forecasts as they were read.
        frame: The table that they come from.
        extra: Item columns that only the forecasts have.
        notes: Receives a sentence if the forecasts are for one part only.
    """
    if not extra:
        return table
    names = listed(extra)
    keys = ["item", "ds", "model"]
    keys += [name for name in ("made", "ahead") if name in table]
    if table["model"].nunique() == 1:
        values = table.assign(actual=table["forecast"])
        parts = _past_twice.without_parts(
            values, frame[extra], notes, "forecasts"
        )
        table = table.loc[parts.index]
    if table.duplicated(keys).any():
        raise ValueError(
            f"The forecasts are split by {names}, and the actuals are not. Add "
            f"up the forecasts of each date first, or pass actuals with {names}"
        )
    single = frame[extra].drop_duplicates()
    if len(single) == 1:
        notes.append(
            f"The forecasts are only for {names} {listed(single.iloc[0])}. The "
            f"actuals have no {names}, so check that they are for the same"
        )
    return table


def read(
    frame: pd.DataFrame,
    other: pd.DataFrame,
    chosen: abc.Mapping[str, str | abc.Sequence[str]],
    notes: list[str],
    combine: str | None,
) -> tuple[pd.DataFrame, pd.DataFrame, _past_columns.Columns]:
    """Reads both tables with the same items and dates.

    Args:
        frame: Table with the forecasts.
        other: Table with the outcomes.
        chosen: Columns named by the user, which can be in either table.
        notes: Receives sentences about how the tables were read.
        combine: How several outcomes become one, if that is known.

    Returns:
        The forecasts, the outcomes and the columns of the forecasts.
    """
    first, second = _sides(frame, other, chosen)
    found = _past_columns.find(
        frame, first, ("date", "forecast"), (_FORECASTS, second)
    )
    known = {**first, "forecast": found.names["forecast"]}
    truth = _past_columns.find(
        other, second, ("date", "actual"), (_ACTUALS, known)
    )
    every = _named((frame, found), (other, truth))
    truth = _named((other, truth), (frame, found))
    items, others = _shared(every.items, truth.items)
    found = dataclasses.replace(found, items=items)
    split = [name for name in truth.items if name not in others]
    truth = dataclasses.replace(truth, items=others)
    notes.append(_past_columns.told(found, _FORECASTS))
    notes.append(_past_columns.told(truth, _ACTUALS))
    frame = _past_dates.tidy(frame, found.names["date"], notes)
    other = _past_dates.tidy(other, truth.names["date"], notes)
    dated = _past_dates.settle(frame, found.names, other, truth.names, notes)
    other = _past_dates.settle(other, truth.names, frame, found.names, notes)
    written = _past_dates.written((dated, found.names), (other, truth.names))
    table = _past_rows.read_forecasts(dated, found, notes, written)
    extra = [name for name in every.items if name not in items]
    table = _whole(table, frame, extra, notes)
    known = _past_rows.read_actuals(other, truth, notes, written)
    known = _past_faults.blank_codes(known, notes)
    loose = {key: name for key, name in second.items() if key != "item"}
    parts = _past_columns.find(other, loose, ()).items
    parts = [name for name in parts if name not in others]
    known = _past_twice.without_parts(known, other[parts], notes, "actuals")
    _past_combine.check_split(known, split, combine)
    if combine is not None:
        known = _past_twice.once(known, other, notes)
    return table, known, found
