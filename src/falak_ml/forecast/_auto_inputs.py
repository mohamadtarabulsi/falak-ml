# SPDX-License-Identifier: SUL-1.0
"""Sort the extra columns of a table by when their values are known."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _calendar_guess as calendar
from falak_ml.forecast import _frequencies
from falak_ml.forecast._column_roles import words

_KEYS = ("unique_id", "ds", "y", "known_at", "available_at")
_CODES = (["id"], ["code"], ["key"], ["zip"])
_MOST_WORDS = 8
_MOST_BLANK = 0.5


@dataclasses.dataclass(frozen=True)
class Inputs:
    """Columns by role, and why the others are not used.

    Attributes:
        known: Numbers filled in for every future date.
        past: Numbers that end with the target.
        static: Numbers that never change in a series.
        categorical: Text that never changes in a series.
        flags: Words of each text column that becomes 0 and 1 columns.
        skipped: Reason for every column left out.
    """

    known: list[str] = dataclasses.field(default_factory=list)
    past: list[str] = dataclasses.field(default_factory=list)
    static: list[str] = dataclasses.field(default_factory=list)
    categorical: list[str] = dataclasses.field(default_factory=list)
    flags: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    skipped: dict[str, str] = dataclasses.field(default_factory=dict)


def ahead(last, freq: str | int, horizon: int) -> pd.Index:
    """Returns the dates to forecast."""
    if isinstance(freq, int):
        return pd.Index(last + freq * np.arange(1, horizon + 1))
    offset = _frequencies.rule(freq)
    return pd.date_range(last, periods=horizon + 1, freq=offset)[1:]


def _useless(values: pd.Series, number: bool) -> str:
    """Explains why a column cannot serve as an input."""
    if number and words(values.name)[-1:] in _CODES:
        return "not used, as it is a code and not an amount"
    if values.nunique() < 2:
        return "not used, as it is always the same"
    if values.isna().mean() > _MOST_BLANK:
        return "not used, as it is mostly blank"
    if not number and values.nunique() > _MOST_WORDS:
        return f"not used, as it has more than {_MOST_WORDS} different texts"
    return ""


def _is_number(values: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(values)


def _constant(history: pd.DataFrame) -> set[str]:
    """Names the columns with one value per series and several overall."""
    groups = history.drop(columns=["ds", "y"]).groupby("unique_id")
    if len(groups) < 2:
        return set()
    counts = groups.nunique(dropna=False).max()
    return set(counts.index[counts == 1])


def sort(data: pd.DataFrame, last, dates: pd.Index) -> Inputs:
    """Assigns a role to every column besides the keys and the target.

    A column counts as known ahead only if the table already holds its value
    for every series and future date. Otherwise the model may use what was
    observed up to each forecast date.

    Args:
        data: Cleaned rows, including future ones without a target.
        last: Last date with a target.
        dates: Dates to forecast.
    """
    found = Inputs()
    history = data[data["ds"] <= last]
    future = data[data["ds"].isin(dates)]
    whole = len(future) == len(dates) * history["unique_id"].nunique()
    constant = _constant(history)
    for name in data.columns.difference(_KEYS, sort=False):
        values, number = history[name], _is_number(history[name])
        if name in constant:
            (found.static if number else found.categorical).append(name)
            continue
        reason = _useless(values, number)
        if reason:
            found.skipped[name] = reason
            continue
        columns = [name]
        if not number:
            entries = sorted(values.dropna().astype(str).unique())
            # Two words need a single column.
            entries = entries[1:] if len(entries) == 2 else entries
            found.flags[name] = entries
            columns = [f"{name}={entry}" for entry in entries]
        filled = whole and future[name].notna().all()
        (found.known if filled else found.past).extend(columns)
    return found


def _flag(data: pd.DataFrame, flags: dict[str, list[str]]) -> pd.DataFrame:
    """Replaces text columns by 0 and 1 columns."""
    added = {
        f"{name}={word}": np.where(
            data[name].isna(), np.nan, data[name].astype(str) == word
        )
        for name, words in flags.items()
        for word in words
    }
    return data.drop(columns=list(flags)).assign(**added)


def _known_at(ds: pd.Series, freq: str | int, horizon: int) -> pd.Series:
    """Dates inputs one horizon back, so that every forecast may use them."""
    if isinstance(freq, int):
        return ds - freq * horizon
    offset = _frequencies.rule(freq)
    # Counting back over the calendar also works for exchange sessions.
    dates = pd.date_range(ds.min(), ds.max(), freq=offset)
    before = pd.date_range(end=ds.min(), periods=horizon + 1, freq=offset)
    every = before[:-1].append(dates)
    return pd.Series(every[calendar.places(ds, freq)], ds.index)


def prepare(
    data: pd.DataFrame, settings, last
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Splits the table at the last target and fills blank inputs.

    A blank input takes the value before it in the same series, or the first
    one if none came before.

    Args:
        data: Cleaned rows sorted by series and date.
        settings: Settings with the role of each column.
        last: Last date with a target.

    Returns:
        The history, and the known inputs of the dates to forecast.
    """
    data = _flag(data, settings.flags)
    numbers = [*settings.known, *settings.past, *settings.static]
    used = [*numbers, *settings.categorical]
    data[numbers] = data[numbers].astype(float)
    groups = data.groupby("unique_id", sort=False)[used]
    data[used] = groups.ffill()
    data[used] = data.groupby("unique_id", sort=False)[used].bfill()
    data[numbers] = data[numbers].fillna(0)
    data[settings.categorical] = data[settings.categorical].fillna("missing")
    keep = ["unique_id", "ds", "y", *used]
    if "available_at" in data:
        keep.append("available_at")
    if settings.known:
        if "known_at" not in data:
            data["known_at"] = _known_at(
                data["ds"], settings.freq, settings.horizon
            )
        keep.append("known_at")
    history = data.loc[data["ds"] <= last, keep]
    if not settings.known:
        return history, None
    dates = ahead(last, settings.freq, settings.horizon)
    columns = ["unique_id", "ds", "known_at", *settings.known]
    return history, data.loc[data["ds"].isin(dates), columns]
