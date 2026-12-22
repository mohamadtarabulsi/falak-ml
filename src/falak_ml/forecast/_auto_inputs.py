# SPDX-License-Identifier: SUL-1.0
"""Sort the extra columns of a table by when their values are known."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _auto_dates
from falak_ml.forecast import _calendar_guess as calendar
from falak_ml.forecast import _frequencies
from falak_ml.forecast import _messy_text as text
from falak_ml.forecast._cleaning_work import day
from falak_ml.forecast._column_roles import words

_KEYS = ("unique_id", "ds", "y", "known_at", "available_at")
_CODES = (["id"], ["code"], ["key"], ["zip"])
_MOST_WORDS = 8
_MOST_BLANK = 0.5
# Share of blanks from which they say something beside a single word.
_SOME_BLANK = 0.05
_NO = {"no", "n", "false", "0", "none"}


@dataclasses.dataclass(frozen=True)
class Inputs:
    """Columns by role, and why the others are not used.

    Attributes:
        known: Numbers filled in for every future date.
        past: Numbers that end with the target.
        static: Numbers that never change in a series.
        categorical: Text that never changes in a series.
        flags: Words of each text column that becomes 0 and 1 columns. An
            empty word is among them if a blank counts as no.
        blanks: Sentence on the blanks of every such column.
        skipped: Reason for every column, or plan of it, that is left out.
    """

    known: list[str] = dataclasses.field(default_factory=list)
    past: list[str] = dataclasses.field(default_factory=list)
    static: list[str] = dataclasses.field(default_factory=list)
    categorical: list[str] = dataclasses.field(default_factory=list)
    flags: dict[str, list[str]] = dataclasses.field(default_factory=dict)
    blanks: dict[str, str] = dataclasses.field(default_factory=dict)
    skipped: dict[str, str] = dataclasses.field(default_factory=dict)


def _said(values: pd.Series) -> pd.Series:
    """Writes entries as words, and blanks as an empty one."""
    return text.whole(values).astype(str).mask(values.isna(), "")


def _means_no(values: pd.Series, number: bool) -> bool:
    """Tells whether a blank says no, as beside yes or names of promotions.

    Beside several numbers, such as prices, it only means that one is unknown,
    and so it does if the column also holds the word no.
    """
    blank, entries = values.isna().mean(), values.dropna().drop_duplicates()
    if blank < _SOME_BLANK or len(entries) > (1 if number else _MOST_WORDS):
        return False
    said = _said(entries).str.lower()
    if said.isin(_NO).any():
        return False
    yes = "1" if number else said.iloc[0]
    return bool(blank > _MOST_BLANK or said.eq(yes).all())


def _useless(values: pd.Series, number: bool) -> str:
    """Explains why a column cannot serve as an input."""
    if number and words(values.name)[-1:] in _CODES:
        return "not used, as it is a code and not an amount"
    if _means_no(values, number):
        return ""
    if values.nunique() < 2:
        return "not used, as it is always the same"
    if values.isna().mean() > _MOST_BLANK:
        more = ". Write 0 where a blank means none" if number else ""
        return f"not used, as it is mostly blank{more}"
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


def _planned(rows: pd.DataFrame, history: pd.Series, no: bool) -> pd.Series:
    """Marks the dates ahead for which a table holds the value of an input.

    Args:
        rows: Dates to forecast with the input, and whether they have a row.
        history: Past values of the input.
        no: Whether a blank counts as no.
    """
    filled = rows[history.name].notna()
    # Without any entry, only a column that is usually blank says no.
    if no and (filled.any() or history.isna().mean() > _MOST_BLANK):
        return rows["_merge"].eq("both")
    return filled


def _gap(rows: pd.DataFrame, planned: pd.Series) -> str:
    """Names the first date without a value in a plan that has others."""
    series, date = rows.loc[planned.idxmin(), ["unique_id", "ds"]]
    who = f"for {series} " if rows["unique_id"].nunique() > 1 else ""
    count = int((~planned).sum()) - 1
    more = f" and in {count:,} more" if count else ""
    return (
        f"future values not used, as they are missing {who}on {day(date)}"
        f"{more}. Fill in every date to forecast to use them"
    )


def _count_blanks(rows: pd.DataFrame, name: str) -> str:
    """Says how the blanks of a column were read."""
    told = f"A blank in {name} counts as no"
    if rows[name].isna().all():
        told += ", also on all future dates. Fill in what is planned there"
    return told


def _add_words(found: Inputs, values: pd.Series, no: bool) -> list[str]:
    """Notes the words of a column and names a 0 and 1 column for each."""
    name = values.name
    entries = sorted(_said(values.dropna().drop_duplicates()))
    # Two words need a single column.
    if len(entries) == 2 and not no:
        entries = entries[1:]
    found.flags[name] = [""] * no + entries
    return [f"{name}={entry}" for entry in entries]


def _place(found: Inputs, values: pd.Series, future: pd.DataFrame) -> None:
    """Adds an input by whether the table holds it for all dates ahead."""
    name, number = values.name, _is_number(values)
    columns, no = [name], _means_no(values, number)
    if no or not number:
        columns = _add_words(found, values, no)
    planned = _planned(future, values, no)
    (found.known if planned.all() else found.past).extend(columns)
    if planned.any() and not planned.all():
        found.skipped[name] = _gap(future, planned)
    elif no and planned.any():
        found.blanks[name] = _count_blanks(future, name)


def sort(data: pd.DataFrame, last, ahead: _auto_dates.Ahead) -> Inputs:
    """Assigns a role to every column besides the keys and the target.

    A column counts as known ahead only if the table already holds its value
    for every date to forecast. Otherwise the model may use what was observed
    up to each forecast date.

    Args:
        data: Cleaned rows, including future ones without a target.
        last: Last date with a target.
        ahead: Series and dates to forecast.
    """
    found = Inputs()
    history = data[data["ds"] <= last]
    future = ahead.wanted.merge(data, "left", indicator=True)
    constant = _constant(history)
    for name in data.columns.difference(_KEYS, sort=False):
        values, number = history[name], _is_number(history[name])
        if name in constant:
            (found.static if number else found.categorical).append(name)
            continue
        reason = _useless(values, number)
        if reason:
            found.skipped[name] = reason
        else:
            _place(found, values, future)
    return found


def _flag(data: pd.DataFrame, flags: dict[str, list[str]]) -> pd.DataFrame:
    """Replaces text columns by 0 and 1 columns.

    A blank stays blank, unless an empty word is listed.
    """
    added = {}
    for name, listed in flags.items():
        said = _said(data[name])
        for word in listed:
            column = said.eq(word).astype(float)
            if "" not in listed:
                column = column.mask(said.eq(""))
            added[f"{name}={word}"] = column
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


def _check_plan(
    data: pd.DataFrame, known: list[str], ahead: _auto_dates.Ahead
) -> None:
    """Explains a known input that ends before the forecast does."""
    rows = ahead.wanted.merge(data, "left")
    blank = rows[known].isna()
    if not blank.any(axis=None):
        return
    place = blank.any(axis=1).idxmax()
    empty = [*blank.columns[blank.loc[place]]]
    series, date = rows.loc[place, ["unique_id", "ds"]]
    # A text column has one input per word, such as color=red.
    name = empty[0].split("=")[0]
    several = rows["unique_id"].nunique() > 1
    who = f"{series} has no {name}" if several else "it has no value"
    ready = ahead.dates.get_loc(date)
    other = (
        f"ask for a horizon of at most {ready}"
        if ready
        else f"take {empty} out of the setting known"
    )
    end = day(rows["ds"].iloc[-1])
    raise ValueError(
        f"{name} is an input known ahead, but {who} on {day(date)}. "
        f"Fill it in up to {end}, or {other}"
    )


def _calendar(first, last, freq: str | int) -> pd.Index:
    """Lists every date between two."""
    if isinstance(freq, int):
        return pd.RangeIndex(first, last + 1, freq)
    return pd.date_range(first, last, freq=_frequencies.rule(freq))


def _complete(
    data: pd.DataFrame, ahead: _auto_dates.Ahead, settings
) -> pd.DataFrame:
    """Gives every date a row, so that its inputs can be filled.

    Series that go on reach the last date to forecast. The others end with
    their own history.
    """
    begin, end = ahead.dates[[0, -1]]
    used = data["unique_id"].isin(ahead.going) | (data["ds"] < begin)
    data = data[used & (data["ds"] <= end)].reset_index(drop=True)
    every = _calendar(data["ds"].min(), end, settings.freq)
    spans = data.groupby("unique_id")["ds"].agg(["min", "max"])
    spans.loc[ahead.going, "max"] = end
    first = every.get_indexer(spans["min"])
    sizes = every.get_indexer(spans["max"]) - first + 1
    ends = np.cumsum(sizes)
    if ends[-1] == len(data):
        return data
    place = np.arange(ends[-1]) + np.repeat(first - ends + sizes, sizes)
    keys = pd.DataFrame(
        {"unique_id": np.repeat(spans.index, sizes), "ds": every[place]}
    )
    present = pd.MultiIndex.from_frame(data[["unique_id", "ds"]])
    added = keys[~pd.MultiIndex.from_frame(keys).isin(present)]
    if "known_at" in data:
        added = added.assign(
            known_at=_known_at(added["ds"], settings.freq, settings.horizon)
        )
    data = pd.concat([data, added], ignore_index=True)
    return data.sort_values(["unique_id", "ds"], ignore_index=True)


def prepare(
    data: pd.DataFrame, settings, last, ahead: _auto_dates.Ahead
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Splits the table at the last target and fills blank inputs.

    A blank input takes the value before it in the same series, or the first
    one if none came before. Inputs known ahead must reach the last date.

    Args:
        data: Cleaned rows sorted by series and date.
        settings: Settings with the role of each column.
        last: Last date with a target.
        ahead: Series and dates to forecast.

    Returns:
        The history, and the known inputs of the dates to forecast.

    Raises:
        ValueError: If a known input ends too early.
    """
    data = _flag(data, settings.flags)
    if settings.known:
        _check_plan(data, settings.known, ahead)
        data = _complete(data, ahead, settings)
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
    columns = ["unique_id", "ds", "known_at", *settings.known]
    return history, data.loc[data["ds"].isin(ahead.dates), columns]
