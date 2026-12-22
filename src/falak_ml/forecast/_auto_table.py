# SPDX-License-Identifier: SUL-1.0
"""Bring a table with any column names into ds, y and unique_id."""

import dataclasses

import pandas as pd

from falak_ml.forecast import _calendar_guess as calendar
from falak_ml.forecast import _cleaning_steps
from falak_ml.forecast import _messy_text as text
from falak_ml.forecast._cleaning_work import integers
from falak_ml.forecast._column_roles import COUNT
from falak_ml.forecast._column_roles import many

_FIELDS = ("unique_id", "ds", "y")
_JOIN = " / "


@dataclasses.dataclass(frozen=True)
class Names:
    """Column names of the source, to write results the way it was written.

    Attributes:
        date: Name for the dates of a forecast.
        target: Name of the forecast quantity.
        labels: Source labels of each series, indexed by unique_id.
    """

    date: str
    target: str
    labels: pd.DataFrame

    def restore(self, rows: pd.DataFrame) -> pd.DataFrame:
        """Replaces unique_id and ds by the columns of the source."""
        labels = self.labels.loc[rows["unique_id"]].reset_index(drop=True)
        rows = rows.drop(columns="unique_id").rename(columns={"ds": self.date})
        return pd.concat([labels, rows.reset_index(drop=True)], axis=1)


def _check(values: pd.Series, read: pd.Series, empty: pd.Series) -> None:
    """Raises an error that names the first row without a date."""
    odd = values[read.isna() & ~empty]
    if len(odd):
        raise ValueError(text.no_date(odd))


def _steps(values: pd.Series) -> pd.Series:
    """Reads periods that are numbered, also as text."""
    values = text.whole(values)
    entries = values.dropna().astype(str)
    steps = entries[entries.str.fullmatch(r"(\d{1,3}|\d{5,7})(\.0)?")]
    if pd.api.types.is_numeric_dtype(values) or len(steps) <= len(entries) / 2:
        return values
    return text.whole(steps.astype(float).reindex(values.index))


def _dates(
    frame: pd.DataFrame, names: list[str], empty: pd.Series
) -> pd.Series:
    """Joins year, month and day columns, and reads steps kept as text.

    Raises:
        ValueError: If a row has no date and is not empty.
    """
    if len(names) == 1:
        source = frame[names[0]]
        values = _steps(source)
        read = values if integers(values) else text.dates(values)[0]
        _check(source, read, empty)
        return values
    parts = {}
    for unit, name in zip(("year", "month", "day"), names):
        parts[unit] = text.numbers(frame[name])[0]
        _check(frame[name], parts[unit], empty)
    return pd.to_datetime({"day": 1, **parts})


def _text(values: pd.Series) -> pd.Series:
    """Writes labels the way they look, without the .0 of whole numbers."""
    return text.whole(values).astype(str).str.strip()


def label(frame: pd.DataFrame, names: list[str]) -> pd.Series:
    """Joins the columns that name a series."""
    first, *others = [_text(frame[name]) for name in names]
    return first.str.cat(others, sep=_JOIN) if others else first


def counted(frame: pd.DataFrame, target: str | list[str]) -> pd.DataFrame:
    """Adds a column of ones if the target is the number of rows."""
    if COUNT not in many(target) or COUNT in frame:
        return frame
    return frame.assign(**{COUNT: 1})


def shape(
    frame: pd.DataFrame,
    date: str | list[str],
    target: str | list[str],
    series: list[str],
) -> tuple[pd.DataFrame, Names]:
    """Builds the long table that forecasting functions expect.

    Args:
        frame: Source table.
        date: Column with dates, or the year, month and day columns.
        target: Column to forecast. Several columns become one series each.
        series: Columns that together name a series.

    Returns:
        The table with unique_id, ds, y and every other column, and the names
        that undo the change. A row without any entry stays, but has no
        unique_id, so that clean_data leaves it out.
    """
    frame = frame.reset_index(drop=True)
    empty = text.empty_rows(frame)
    frame.loc[empty] = None
    dates, targets = many(date), many(target)
    frame = counted(frame, target)
    rest = frame.columns.difference([*dates, *targets, *series], sort=False)
    # Another column may already use the name of a field.
    others = frame[rest].rename(columns={name: f"{name}_" for name in _FIELDS})
    base = others.assign(ds=_dates(frame, dates, empty))
    parts = []
    for name in targets:
        key = frame[series]
        if len(targets) > 1:
            key = key.assign(column=name)
        labels = pd.Series("series", frame.index)
        if len(key.columns):
            labels = label(key, list(key))
        labels = labels.mask(empty)
        part = {"unique_id": labels, "y": frame[name].rename("y")}
        parts.append(base.assign(**part, _column=name))
    table = pd.concat(parts, ignore_index=True)
    source = pd.concat([frame[series]] * len(targets), ignore_index=True)
    if len(targets) > 1:
        source["column"] = table["_column"]
    labels = source.set_axis(table["unique_id"].to_numpy())
    labels = labels[labels.index.notna() & ~labels.index.duplicated()]
    labels = labels.infer_objects().apply(text.whole)
    names = Names(
        dates[0] if len(dates) == 1 else "date",
        targets[0] if len(targets) == 1 else "value",
        labels,
    )
    return table.drop(columns="_column"), names


def periods(table: pd.DataFrame, freq: str | int | None) -> str | int | None:
    """Returns the calendar to combine rows into, if they follow none.

    Args:
        table: Long table made by shape.
        freq: Calendar chosen by the user, if any.
    """
    if freq is not None or integers(table["ds"]):
        return freq
    ds = text.dates(table["ds"])[0]
    rows = pd.DataFrame({"unique_id": table["unique_id"], "ds": ds}).dropna()
    rows = rows.drop_duplicates().sort_values(["unique_id", "ds"])
    codes = pd.factorize(rows["unique_id"])[0]
    return calendar.fallback(rows["ds"], codes)


def repeated(table: pd.DataFrame, freq: str | int | None) -> bool:
    """Tells whether different rows share a period within a series."""
    table = table.dropna(subset="ds")
    if (
        not _cleaning_steps.told_apart(table)
        and table.duplicated(["unique_id", "ds"]).any()
    ):
        return True
    rows = table.drop_duplicates()
    if freq is not None and not integers(rows["ds"]):
        ds = text.dates(rows["ds"])[0]
        rows = rows.assign(ds=calendar.label(ds, freq))
        # Dates off the calendar also have to move to a period.
        if (rows["ds"] != ds).any():
            return True
    return bool(rows.duplicated(["unique_id", "ds"]).any())


def mixed(table: pd.DataFrame, freq: str | int) -> list[str]:
    """Names the text columns that differ between the rows of one period."""
    others = table.columns.difference(_FIELDS, sort=False)
    names = [
        name
        for name in others
        if not pd.api.types.is_numeric_dtype(table[name])
        and not text.looks_numeric(table[name])
    ]
    if not names or integers(table["ds"]):
        return names
    period = calendar.label(text.dates(table["ds"])[0], freq)
    counts = table.groupby([table["unique_id"], period])[names].nunique()
    return list(counts.columns[(counts > 1).any()])
