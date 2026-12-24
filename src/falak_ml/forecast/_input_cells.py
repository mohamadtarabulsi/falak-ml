# SPDX-License-Identifier: SUL-1.0
"""Turn blank cells and words of input columns into numbers."""

from collections import abc
from typing import Any
import warnings

import numpy as np
import pandas as pd

from falak_ml.forecast import _messy_text

_MOST = 50


def _blank(values: pd.Series) -> pd.Series:
    """Marks empty cells, which a CSV file read as text holds as ''."""
    empty = values.isna()
    if values.dtype.kind in "biufmM":
        return empty
    text = values.map(lambda cell: isinstance(cell, str) and not cell.strip())
    return empty | text.fillna(False).astype(bool)


def _words(values: pd.Series) -> list[str] | None:
    """Lists the words of a text column, or None if any cell is a number."""
    if values.dtype.kind in "biufmM":
        return None
    kept = values[~_blank(values)].unique()
    words = [cell for cell in kept if isinstance(cell, str)]
    if not words or len(words) < len(kept):
        return None
    numbers = _messy_text.plain_numbers(pd.Series(kept, dtype=object))
    if numbers.notna().any():
        return None
    return sorted({cell.strip() for cell in words})


def expand(data: pd.DataFrame, names: abc.Sequence[str]) -> tuple[str, ...]:
    """Names one input per word of each text column.

    A column offer with the words none and sale becomes the inputs
    offer=none and offer=sale, which derive fills with 1 and 0. Numbers stay
    as they are, and so does a column that mixes numbers and text, because
    that is usually a typing mistake.

    Args:
        data: Table with the columns.
        names: Inputs as the user listed them.
    """
    if not isinstance(names, abc.Sequence) or isinstance(names, str):
        return names
    result = []
    for name in names:
        single = isinstance(name, str) and name in data.columns
        values = data[name] if single and data.columns.is_unique else None
        words = None if values is None else _words(values)
        if words is not None and len(words) > _MOST:
            raise ValueError(
                f"{name} holds {len(words)} different words, and each would "
                f"become an input. Group them to at most {_MOST}, or leave "
                "the column out"
            )
        result += [name] if words is None else [f"{name}={w}" for w in words]
    return tuple(result)


def apart(categorical: abc.Iterable[str], names: abc.Sequence[str]) -> None:
    """Refuses a column that is a fixed label and an input that changes."""
    for name in categorical:
        if name in names:
            raise ValueError(
                f"{name} is listed twice. Leave it out of categorical, which "
                "holds labels that never change within a series. Words in "
                "known and past columns need no list of their own"
            )


def by_lead(data: pd.DataFrame, choices: Any) -> Any:
    """Names the inputs of text columns in a choice of inputs per lead."""
    if not isinstance(choices, abc.Mapping):
        return choices
    return {lead: expand(data, names) for lead, names in choices.items()}


def derive(data: pd.DataFrame, names: abc.Iterable[str]) -> pd.DataFrame:
    """Adds the inputs of text columns, such as offer=sale, to a table."""
    wanted = {}
    for name in names:
        if isinstance(name, str) and name not in data.columns:
            column, found, word = name.partition("=")
            if found and column in data.columns:
                wanted.setdefault(column, []).append(word)
    added = {}
    for column, words in wanted.items():
        blank = _blank(data[column])
        cells = data[column].astype(object).where(~blank)
        cells = cells.map(lambda cell: str(cell).strip(), na_action="ignore")
        new = sorted(set(cells.dropna().unique()).difference(words))
        if new:
            unknown = ", ".join(new[:5])
            warnings.warn(
                f"{column} holds {unknown}, which the model has "
                "never seen, so it counts as none of the known words",
                UserWarning,
                stacklevel=2,
            )
        for word in words:
            flags = cells.eq(word).astype(float)
            added[f"{column}={word}"] = flags.mask(blank)
    return data.assign(**added) if added else data


def notice(counts: abc.Mapping[str, int]) -> str:
    """Says how many blank cells of each column were filled."""
    columns = ", ".join(f"{name} ({n} rows)" for name, n in counts.items())
    return f"Blank past inputs take the value before them: {columns}"


def starts(
    data: pd.DataFrame,
    names: abc.Sequence[str],
    ids: pd.Series,
    dates: pd.Series,
) -> dict[str, pd.Series]:
    """Finds the date of the first value of each input in each series."""
    return {
        name: dates.mask(_blank(data[name])).groupby(ids).min()
        for name in names
    }


def fill(
    data: pd.DataFrame,
    names: abc.Sequence[str],
    ids: pd.Series | str,
    dates: pd.Series,
) -> pd.DataFrame:
    """Gives a blank past cell the value before it in the same series.

    The first cells of a series take the first value that follows. Rows
    without a target are the plan, whose blanks still stop the forecast.

    Args:
        data: Table with y and the input columns.
        names: Input columns.
        ids: Series of each row, or the name of the only one.
        dates: Date of each row.
    """
    past = data["y"].notna()
    order = np.argsort(dates.to_numpy(), kind="stable")
    series = pd.Series(ids, dates.index).to_numpy()[order]
    changed, counts = {}, {}
    for name in dict.fromkeys(names):
        blank = _blank(data[name])
        if not (blank & past).any():
            continue
        cells = data[name].mask(blank).infer_objects().iloc[order]
        cells = cells.set_axis(order).groupby(series, sort=False).ffill()
        cells = cells.groupby(series, sort=False).bfill()
        cells = cells.sort_index().set_axis(data.index)
        filled = blank & past & cells.notna()
        changed[name] = data[name].where(~filled, cells)
        if filled.any():
            counts[name.partition("=")[0]] = int(filled.sum())
    if counts:
        warnings.warn(notice(counts), UserWarning, stacklevel=2)
    return data.assign(**changed) if changed else data
