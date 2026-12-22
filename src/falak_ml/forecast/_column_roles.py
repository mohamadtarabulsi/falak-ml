# SPDX-License-Identifier: SUL-1.0
"""Work out which columns hold the dates, the target and the series."""

from collections import abc
import dataclasses
import itertools
import re

import pandas as pd

from falak_ml.forecast import _cleaning_work
from falak_ml.forecast import _messy_text as text
from falak_ml.forecast import _stock_rules

_DATES = (
    "ds date datetime timestamp day week month quarter period time year"
).split()
_TARGETS = (
    "y target sales demand units quantity qty orders revenue amount close "
    "consumption load usage visitors visits traffic passengers count price "
    "volume value total paid spent income turnover"
).split()
_SERIES = (
    "unique_id id series item sku product store shop site station sensor "
    "location warehouse region market city state country ticker symbol "
    "customer client account brand category department dept family group name "
    "code"
).split()
# Whole numbers under one of these names count the rows of a list.
_NUMBERED = set("invoice order transaction receipt ticket".split())
# A column of units left has one of these words and no others than the second.
_STOCK = {"stock", "inventory", "hand"}
_STOCK_WORDS = _STOCK | set(
    "on in is at end of day units qty quantity level left closing available "
    "store shelf".split()
)
# The target that counts rows, such as visits or tickets, in place of a column.
COUNT = "rows"
_SAMPLE = 200
# Column names that an error lists at most.
_SHOWN = 5
# Rows that a series needs on average, so that order numbers are none.
FEWEST = 5
# Share of rows that may repeat a date before a series column is needed.
_REPEATED = 0.02


@dataclasses.dataclass(frozen=True)
class Roles:
    """Columns of a source table by purpose.

    Attributes:
        date: Column with dates, or the year, month and day columns.
        target: Column to forecast, or several with one series each.
        series: Columns that together name a series.
        reasons: Why each was picked, by role.
    """

    date: str | list[str]
    target: str | list[str]
    series: list[str]
    reasons: dict[str, str]


def words(name: str) -> list[str]:
    """Splits a column name such as salesAmount or Store_ID."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    return re.findall(r"[a-z]+", spaced.lower())


def _rank(name: str, known: list[str]) -> int:
    """Returns the position of the best known word, or the list length."""
    name = str(name)
    if name.lower() in known:
        return known.index(name.lower())
    places = [known.index(word) for word in words(name) if word in known]
    return min(places, default=len(known))


def typed(values: pd.Series) -> pd.Series:
    """Reads numbers stored as text, but keeps codes such as 007."""
    if pd.api.types.infer_dtype(values, skipna=True) not in text.KINDS:
        return values
    ready = pd.api.types.is_numeric_dtype(values)
    if not ready and values.astype(str).str.match(r"\s*[+-]?0\d").any():
        return values
    try:
        numbers = text.numbers(values)[0]
    except ValueError:
        return values
    return numbers if numbers.isna().any() else text.whole(numbers)


def _is_date(values: pd.Series) -> bool:
    """Tells whether a column holds timestamps or text that reads as such."""
    if pd.api.types.is_numeric_dtype(values):
        return False
    if pd.api.types.is_datetime64_any_dtype(values):
        return True
    sample = values.dropna().drop_duplicates()[:_SAMPLE]
    if sample.empty:
        return False
    try:
        text.dates(sample)
    except ValueError:
        return False
    return True


def _is_mostly_date(values: pd.Series) -> bool:
    """Tells whether over half of the entries are dates, as above a total."""
    if pd.api.types.is_numeric_dtype(values):
        return False
    return len(text.undated(values)) < (~text.is_blank(values)).sum() / 2


def _is_step(values: pd.Series, name: str) -> bool:
    """Tells whether whole numbers count periods, as years do."""
    return _rank(name, _DATES) < len(_DATES) and (
        _cleaning_work.integers(values) and values.nunique() > 12
    )


def _dated(
    frame: pd.DataFrame, test: abc.Callable[[pd.Series], bool] = _is_date
) -> tuple[str, str] | None:
    """Finds a column of timestamps."""
    found = [name for name in frame if test(frame[name])]
    if not found:
        return None
    best = min(found, key=lambda name: _rank(name, _DATES))
    others = ", ".join(name for name in found if name != best)
    return best, "holds dates" + (f". {others} also holds dates" * bool(others))


def _parts(frame: pd.DataFrame) -> tuple[list[str], str] | None:
    """Finds a year and a month in separate columns."""
    names = {str(name).lower(): name for name in frame}
    if not {"year", "month"} <= names.keys():
        return None
    units = [unit for unit in ("year", "month", "day") if unit in names]
    return [names[unit] for unit in units], "together give the date"


def _steps(frame: pd.DataFrame) -> tuple[str, str] | None:
    """Finds whole numbers that count periods."""
    found = [name for name in frame if _is_step(frame[name], name)]
    if not found:
        return None
    return min(found, key=lambda name: _rank(name, _DATES)), "counts periods"


def _dateless(frame: pd.DataFrame) -> str:
    """Explains what a table without a column of dates needs."""
    names = pd.Series(list(map(str, frame)))
    names = names[~text.is_blank(names)]
    for year in ("", " 2000"):  # Names such as Jan have no year.
        periods = names.drop(text.undated(names + year).index)
        if len(periods) > 1:
            example = " and ".join(map(repr, periods[:2]))
            return (
                f"The table has one column per period, such as {example}. A "
                "forecast needs one row per period, with all dates in one "
                "column and all numbers in another. Turn the columns into "
                "rows first, with Unpivot Columns in Excel or melt in pandas"
            )
    return (
        "No column holds dates such as 2025-01-31. Add one, or pass date= with "
        "the column that numbers the days, weeks or months. The columns are "
        f"{list(frame)}"
    )


def _date(frame: pd.DataFrame) -> tuple[str | list[str], str]:
    """Finds the calendar of the table."""
    found = _dated(frame) or _parts(frame) or _steps(frame)
    # Reading all entries will name the one that is no date, such as a total.
    found = found or _dated(frame, _is_mostly_date)
    if found is None:
        raise ValueError(_dateless(frame))
    return found


def _is_code(values: pd.Series, name: str) -> bool:
    """Tells whether whole numbers under this name are labels, not amounts."""
    return (
        pd.api.types.is_integer_dtype(values)
        and (
            _rank(name, _SERIES) < len(_SERIES)
            or bool(_NUMBERED & {*words(name)})
        )
        and _rank(name, _TARGETS) == len(_TARGETS)
    )


def _amounts(frame: pd.DataFrame) -> list[str]:
    """Lists the columns of numbers that are no labels."""
    numbers = frame.select_dtypes("number")
    return [name for name in numbers if not _is_code(frame[name], name)]


def _is_list(frame: pd.DataFrame, date: list[str]) -> bool:
    """Tells whether several rows share a day, as in a list of orders."""
    days = frame[date]
    if len(date) == 1 and not pd.api.types.is_numeric_dtype(days[date[0]]):
        days = days.assign(
            **{date[0]: text.dates(days[date[0]])[0].dt.floor("D")}
        )
    return _repeated(days, date) > _REPEATED


def _target(
    frame: pd.DataFrame, date: list[str], used: list[str]
) -> tuple[str, str]:
    """Finds the only number, or the one with the most telling name."""
    frame = frame.dropna(axis=1, how="all")
    used = {*date, *filter(None, used)}
    names = _amounts(frame.drop(columns=used.intersection(frame)))
    if len(names) == 1:
        return names[0], "is the only column of numbers"
    named = sorted(names, key=lambda name: _rank(name, _TARGETS))
    ranks = [_rank(name, _TARGETS) for name in named]
    if ranks and ranks[0] < len(_TARGETS) and ranks[0] < ranks[1]:
        return named[0], "has the name of something to forecast"
    if not names:
        if _is_list(frame, date):
            return COUNT, "the rows of a period, as no column holds amounts"
        raise ValueError(f"No column of numbers in {list(frame)}")
    example = ", ".join(repr(name) for name in names[:2])
    raise ValueError(
        f"Several columns could be the target: {names}. Pass one, as in "
        f"target={names[0]!r}, or target=[{example}] to forecast each"
    )


def stock_names(frame: pd.DataFrame) -> list[str]:
    """Lists the columns that are named like the units left."""
    names = {name: set(words(name)) for name in frame}
    return [
        name
        for name, found in names.items()
        if found & _STOCK and found <= _STOCK_WORDS
    ]


def stock(frame: pd.DataFrame) -> str | None:
    """Finds the column with the units left, if some rows show none.

    Args:
        frame: Source table without the columns that have another role.
    """
    for name in stock_names(frame):
        try:
            left = _stock_rules.read(frame[name])
        except ValueError:
            continue
        if (left == 0).any():
            return name
    return None


def _is_label(values: pd.Series, name: str) -> bool:
    """Tells whether a column can name a series."""
    if pd.api.types.is_integer_dtype(values):
        return _rank(name, _SERIES) < len(_SERIES)
    return not pd.api.types.is_numeric_dtype(values) and not _is_date(values)


def _repeated(frame: pd.DataFrame, names: list[str]) -> float:
    """Returns the share of rows that repeat an earlier key."""
    return float(frame.duplicated(names).mean())


def _series(
    frame: pd.DataFrame, date: list[str], target: list[str]
) -> tuple[list[str], str]:
    """Finds the fewest labels that separate rows of the same date."""
    frame = frame.drop_duplicates()
    if _repeated(frame, date) <= _REPEATED:
        return [], "every date appears once"
    labels = [
        name
        for name in frame
        if name not in (*date, *target)
        and 1 < frame[name].nunique() <= len(frame) / FEWEST
        and _is_label(frame[name], name)
    ]
    labels.sort(key=lambda name: (_rank(name, _SERIES), frame[name].nunique()))
    for size in (1, 2, 3):
        for names in itertools.combinations(labels[:8], size):
            if _repeated(frame, [*date, *names]) <= _REPEATED:
                return list(names), "separates rows of the same date"
    reason = "no column separates rows of the same date, so they are combined"
    if labels:
        reason += f". Pass series={labels[0]!r} for a forecast of each one"
    return [], reason


def _is_amount(values: pd.Series) -> bool:
    """Tells whether entries are numbers or dates."""
    return pd.api.types.is_numeric_dtype(typed(values)) or _is_date(values)


def _check_header(frame: pd.DataFrame) -> None:
    """Raises an error if a title takes the place of the column names.

    The first row then leaves names empty, and the real one stands above the
    numbers of such a column.
    """
    for name in frame:
        if not re.fullmatch(r"\s*|Unnamed: \d+", str(name)):
            continue
        values = frame[name][~text.is_blank(frame[name])]
        if _is_amount(values[1:]) and not _is_amount(values[:1]):
            row = frame.loc[values.index[0]]
            names = [repr(str(cell)) for cell in row[~text.is_blank(row)]]
            shown = ", ".join(names[:_SHOWN])
            more = ", ..." if len(names) > _SHOWN else ""
            raise ValueError(
                "The first row has to hold the column names, which are "
                f"{shown}{more}. Delete the rows above them"
            )


def many(names) -> list[str]:
    """Wraps a single name in a list."""
    return [names] if isinstance(names, str) else list(names or ())


def by_name(frame: pd.DataFrame, name: str) -> str:
    """Finds a column whose name may be typed in another case."""
    if name in frame:
        return name
    alike = [
        column
        for column in frame
        if str(column).strip().casefold() == str(name).strip().casefold()
    ]
    if len(alike) != 1:
        raise ValueError(f"No column {name!r} in {list(frame)}")
    return alike[0]


def find(
    frame: pd.DataFrame,
    date: str | list[str] | None = None,
    target: str | list[str] | None = None,
    series: str | list[str] | None = None,
) -> Roles:
    """Picks the columns that were not named by the user.

    Args:
        frame: Source table.
        date: Column with dates, if known.
        target: Column to forecast, if known.
        series: Columns that name a series, if known. Pass an empty list if
            the whole table is one series.

    Returns:
        The role of each column and the reason for it.

    Raises:
        ValueError: If a name is not in the table, or a role is unclear.
    """
    frame = frame.reset_index(drop=True)
    frame = frame[~text.empty_rows(frame)]
    _check_header(frame)
    named = [*many(date), *many(target), *many(series)]
    missing = [name for name in named if name not in frame and name != COUNT]
    if missing:
        raise ValueError(f"No column {missing[0]!r} in {list(frame)}")
    frame = frame.apply(typed)
    reasons = dict.fromkeys(("date", "target", "series"), "you chose it")
    if date is None:
        rest = frame.drop(
            columns=[*many(target), *many(series)], errors="ignore"
        )
        date, reasons["date"] = _date(rest)
    if target is None:
        used = [*many(series)]
        used += [stock(frame.drop(columns=[*many(date), *used]))]
        target, reasons["target"] = _target(frame, many(date), used)
    if series is None:
        series, reasons["series"] = _series(frame, many(date), many(target))
    return Roles(date, target, many(series), reasons)
