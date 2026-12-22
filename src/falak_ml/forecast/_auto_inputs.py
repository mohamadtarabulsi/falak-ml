# SPDX-License-Identifier: SUL-1.0
"""Sort the extra columns of a table by when their values are known."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _auto_history
from falak_ml.forecast import _calendar_guess as calendar
from falak_ml.forecast import _frequencies
from falak_ml.forecast._cleaning_work import day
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


def _ahead(data: pd.DataFrame, going: pd.Index, dates: pd.Index):
    """Returns the rows to forecast by date, blank where the table has none."""
    keys = pd.MultiIndex.from_product([dates, going], names=["ds", "unique_id"])
    return keys.to_frame(index=False).merge(data, "left", ["ds", "unique_id"])


def sort(data: pd.DataFrame, last, dates: pd.Index, going: pd.Index) -> Inputs:
    """Assigns a role to every column besides the keys and the target.

    A column counts as known ahead only if the table already holds its value
    for every future date of the series that go on. Otherwise the model may
    use what was observed up to each forecast date.

    Args:
        data: Cleaned rows, including future ones without a target.
        last: Last date with a target.
        dates: Dates to forecast.
        going: Series to forecast.
    """
    found = Inputs()
    history = data[data["ds"] <= last]
    future = _ahead(data, going, dates)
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
        filled = future[name].notna().all()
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


def _check_plan(rows: pd.DataFrame, settings, dates: pd.Index) -> None:
    """Explains a known input that ends before the forecast does.

    Args:
        rows: Rows to forecast by date, blank where the table has none.
        settings: Settings with the known inputs.
        dates: Dates to forecast.
    """
    blank = rows[settings.known].isna()
    if not blank.any(axis=None):
        return
    place = blank.any(axis=1).idxmax()
    known = blank.columns[blank.loc[place]][0]
    series, date = rows.loc[place, ["unique_id", "ds"]]
    # A text column has one input per word, such as color=red.
    name = known.split("=")[0]
    several = rows["unique_id"].nunique() > 1
    who = f"{series} has no {name}" if several else "it has no value"
    ready = dates.get_loc(date)
    other = (
        f"ask for a horizon of at most {ready}"
        if ready
        else f"take {known!r} out of the setting known to forecast without it"
    )
    raise ValueError(
        f"{name} is an input known ahead, but {who} on {day(date)}. "
        f"Fill it in up to {day(dates[-1])}, or {other}"
    )


def _calendar(first, last, freq: str | int) -> pd.Index:
    """Lists every date between two."""
    if isinstance(freq, int):
        return pd.RangeIndex(first, last + 1, freq)
    return pd.date_range(first, last, freq=_frequencies.rule(freq))


def _complete(data: pd.DataFrame, going: pd.Index, dates: pd.Index, settings):
    """Gives every date a row, so that its inputs can be filled.

    Series that go on reach the last date to forecast. The others end with
    their own history.
    """
    wanted = data["unique_id"].isin(going) | (data["ds"] < dates[0])
    wanted &= data["ds"] <= dates[-1]
    data = data[wanted].reset_index(drop=True)
    every = _calendar(data["ds"].min(), dates[-1], settings.freq)
    spans = data.groupby("unique_id")["ds"].agg(["min", "max"])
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
    data: pd.DataFrame, settings, last
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Splits the table at the last target and fills blank inputs.

    A blank input takes the value before it in the same series, or the first
    one if none came before. Inputs known ahead must reach the last date.

    Args:
        data: Cleaned rows sorted by series and date.
        settings: Settings with the role of each column.
        last: Last date with a target.

    Returns:
        The history, and the known inputs of the dates to forecast.

    Raises:
        ValueError: If a known input ends too early.
    """
    data = _flag(data, settings.flags)
    freq, dates = settings.freq, ahead(last, settings.freq, settings.horizon)
    if settings.known:
        going = _auto_history.going(data, freq, settings.max_gap)
        _check_plan(_ahead(data, going, dates), settings, dates)
        data = _complete(data, going, dates, settings)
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
            data["known_at"] = _known_at(data["ds"], freq, settings.horizon)
        keep.append("known_at")
    history = data.loc[data["ds"] <= last, keep]
    if not settings.known:
        return history, None
    columns = ["unique_id", "ds", "known_at", *settings.known]
    return history, data.loc[data["ds"].isin(dates), columns]
