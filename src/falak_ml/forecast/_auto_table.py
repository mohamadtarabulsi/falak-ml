# SPDX-License-Identifier: SUL-1.0
"""Bring a table with any column names into ds, y and unique_id."""

import dataclasses

import pandas as pd

from falak_ml.forecast import _auto_dates
from falak_ml.forecast import _calendar_guess as calendar
from falak_ml.forecast import _cleaning_steps
from falak_ml.forecast import _column_roles as roles
from falak_ml.forecast import _frequencies
from falak_ml.forecast import _messy_text as text
from falak_ml.forecast._cleaning_work import integers

_FIELDS = ("unique_id", "ds", "y")
_JOIN = " / "
_DAY = pd.Timedelta(1, "D")
# Share of rows that may fall into the week or month of another by mistake.
_EARLY = 0.05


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


def _dates(
    frame: pd.DataFrame, names: list[str], empty: pd.Series
) -> pd.Series:
    """Joins year, month and day columns, and reads steps kept as text.

    Raises:
        ValueError: If a row has no date and is not empty.
    """
    if len(names) == 1:
        source = frame[names[0]]
        values = text.steps(source)
        read = values if integers(values) else text.dates(values)[0]
        _check(source, read, empty)
        return values
    parts = {}
    for unit, name in zip(("year", "month", "day"), names):
        parts[unit] = pd.to_numeric(frame[name], errors="coerce")
        if parts[unit].isna().all():
            parts[unit] = text.numbers(frame[name])[0]
        _check(frame[name], parts[unit], empty)
    return pd.to_datetime({"day": 1, **parts})


def _labels(values: pd.Series) -> pd.Series:
    """Writes labels the way they look, without the .0 of whole numbers."""
    labels = text.whole(values).astype(str).str.strip()
    # Blank cells differ between file formats, such as nan, None or nothing.
    return labels.mask(values.isna() | labels.eq(""), f"no {values.name}")


def label(frame: pd.DataFrame, names: list[str]) -> pd.Series:
    """Joins the columns that name a series."""
    first, *others = [_labels(frame[name]) for name in names]
    return first.str.cat(others, sep=_JOIN) if others else first


def _emptied(values: pd.Series) -> pd.Series:
    """Marks blank cells as missing, which text files write as empty text."""
    if values.dtype.kind != "O":
        return values
    return values.mask(values.astype(str).str.strip().eq(""))


def counted(frame: pd.DataFrame, target: str | list[str]) -> pd.DataFrame:
    """Adds a column of ones if the target is the number of rows."""
    if roles.COUNT not in roles.many(target) or roles.COUNT in frame:
        return frame
    return frame.assign(**{roles.COUNT: 1})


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
    dates, targets = roles.many(date), roles.many(target)
    frame = counted(frame, target)
    rest = frame.columns.difference([*dates, *targets, *series], sort=False)
    # Another column may already use the name of a field.
    others = frame[rest].rename(columns={name: f"{name}_" for name in _FIELDS})
    base = others.apply(_emptied).assign(ds=_dates(frame, dates, empty))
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


def _period(ds: pd.Series, freq: str) -> pd.Series:
    """Returns the period of each date."""
    return calendar.label(text.dates(ds)[0], freq)


def repeated(table: pd.DataFrame, freq: str | int | None) -> bool:
    """Tells whether different rows share a period within a series."""
    table, keys = table.dropna(subset="ds"), ["unique_id", "ds"]
    if not _cleaning_steps.told_apart(table) and table.duplicated(keys).any():
        return True
    rows = table.drop_duplicates()
    if rows.duplicated(keys).any() or freq is None or integers(rows["ds"]):
        return bool(rows.duplicated(keys).any())
    same = rows.assign(ds=_period(rows["ds"], freq)).duplicated(keys).mean()
    # A date typed a day early can fall into the week or month before.
    return same > (_EARLY if _frequencies.spacing(freq) > _DAY else 0)


def moved(table: pd.DataFrame, freq: str | int | None) -> str:
    """Says where the dates of single rows go if they are off the calendar."""
    ds = table["ds"].dropna()
    if freq is None or integers(ds):
        return ""
    if (_period(ds, freq) == text.dates(ds)[0]).all():
        return ""
    name = _auto_dates.PERIODS.get(freq.partition("-")[0], "period")
    place = f"start of the {name}"
    if _frequencies.spacing(freq) > _DAY:
        side = "last" if calendar.ends(freq) else "first"
        place = f"{side} day of the {name}"
    return f"nearly every {name} has one row, and its date moves to the {place}"


def _is_amount(table: pd.DataFrame, name: str) -> bool:
    """Tells numbers with a useful average from texts and labels.

    A few whole numbers that tell the rows of a date apart are labels too,
    such as the numbers of three machines.
    """
    values = table[name]
    if not (
        pd.api.types.is_numeric_dtype(values) or text.looks_numeric(values)
    ):
        return False
    values = roles.typed(values)
    if roles.is_label(values, name):
        return False
    whole = pd.api.types.is_integer_dtype(values)
    if not whole or values.nunique() > len(table) / roles.FEWEST:
        return True
    same = table.duplicated(["unique_id", "ds", name]).mean()
    return same > roles.REPEATED


def mixed(table: pd.DataFrame, freq: str | int) -> list[str]:
    """Names the texts and labels that differ between rows of one period."""
    table = table.dropna(subset="ds").drop_duplicates()
    others = table.columns.difference(_FIELDS, sort=False)
    names = [name for name in others if not _is_amount(table, name)]
    if not names:
        return names
    period = table["ds"]
    if not integers(period):
        period = calendar.label(text.dates(period)[0], freq)
    counts = table.groupby([table["unique_id"], period])[names].nunique()
    return list(counts.columns[(counts > 1).any()])
