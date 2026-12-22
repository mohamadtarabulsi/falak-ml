# SPDX-License-Identifier: SUL-1.0
"""Decides how to read each input column and turns it into model inputs."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd
from sklearn import base
from sklearn import decomposition
from sklearn import pipeline
from sklearn.feature_extraction import text as text_features

from falak_ml.forecast import _messy_text

ROLES = ("number", "category", "date", "text", "ignored")
# Histogram trees accept at most 255 categories including missing ones.
_MOST_LEVELS = 250
_OTHER = "(other)"
_MOSTLY = 0.95
_MARKS = r"[,\s$€£%]"
_PLAIN = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
_PADDED = r"0\d+"
BLANK = ("", "na", "n/a", "nan", "none", "null", "-", "?")


@dataclasses.dataclass(frozen=True)
class Column:
    """One input with its role and what changed when it was read."""

    name: str
    role: str
    note: str = ""


def _filled(values: pd.Series) -> pd.Series:
    """Trims text, treats placeholders as missing and writes 3.0 as 3."""
    if pd.api.types.is_float_dtype(values):
        # A missing value turns whole codes such as 3 into 3.0.
        whole = values.dropna().mod(1).eq(0).all()
        values = values.astype("Int64") if whole else values
    trimmed = values.astype("string").str.strip()
    trimmed = trimmed.mask(trimmed.str.lower().isin(BLANK))
    return trimmed.str.replace(r"^(-?\d+)\.0+$", r"\1", regex=True)


def _padded(filled: pd.Series) -> bool:
    """Finds codes such as 07030, which lose a digit as numbers."""
    return bool(filled.str.fullmatch(_PADDED).any())


def convert(
    frame: pd.DataFrame, answers: abc.Iterable[str] = ()
) -> pd.DataFrame:
    """Turns text columns that hold only plain numbers into numbers.

    CSV files store every value as text. Codes with leading zeros stay text.

    Args:
        frame: Table as it was read.
        answers: Columns to predict or compare, which may also be written as
            $1,250. Inputs like that are read later, in the same way for
            training and new rows.
    """
    changed = frame.copy(deep=False)
    for name in frame.select_dtypes(["object", "string"]):
        filled = _filled(frame[name])
        given = filled.dropna()
        if len(given) and given.str.fullmatch(_PLAIN).all():
            if not _padded(given):
                changed[name] = pd.to_numeric(filled)
    for name in frame.columns.intersection(list(answers)):
        if _messy_text.looks_numeric(changed[name]):
            changed[name] = _messy_text.numbers(changed[name])[0]
    return changed


def _numbers(values: pd.Series) -> pd.Series:
    """Reads text such as 1,250 or $3.50, leaving other text missing."""
    plain = _filled(values).str.replace(_MARKS, "", regex=True)
    return pd.to_numeric(plain, errors="coerce").astype(float)


def read_dates(values: pd.Series) -> pd.Series:
    """Reads dates without a time zone, leaving other text missing."""
    if pd.api.types.is_datetime64_any_dtype(values):
        dates = pd.Series(values)
    else:
        dates = pd.to_datetime(
            _filled(values), errors="coerce", format="mixed", utc=True
        )
    if dates.dt.tz is not None:
        dates = dates.dt.tz_convert("UTC").dt.tz_localize(None)
    return dates


def _parsed(filled: pd.Series, read: abc.Callable) -> bool:
    """Returns whether nearly all given values can be read."""
    given = filled.dropna()
    return bool(len(given)) and read(given).notna().mean() >= _MOSTLY


def _number(name: str, values: pd.Series) -> Column:
    """Ignores row numbers, which only identify an example."""
    given = values.dropna()
    if (
        pd.api.types.is_integer_dtype(values)
        and len(given) > 2
        and given.is_unique
        and given.max() - given.min() == len(given) - 1
    ):
        return Column(name, "ignored", "counts the rows")
    return Column(name, "number")


def _words(name: str, values: pd.Series) -> Column:
    """Tells numbers, dates, categories, sentences and row IDs apart."""
    filled = _filled(values)
    if not _padded(filled) and _parsed(filled, _numbers):
        return Column(name, "number", "was stored as text")
    if _parsed(filled, read_dates):
        return Column(name, "date", "was stored as text")
    given = filled.dropna()
    distinct = given.nunique()
    if given.str.count(r"\s+").mean() >= 3 and distinct > len(given) / 4:
        return Column(name, "text")
    if distinct > 20 and distinct > 0.95 * len(given):
        return Column(name, "ignored", "has a different value in every row")
    return Column(name, "category")


def _role(name: str, values: pd.Series) -> Column:
    """Chooses the role of one column from its values alone."""
    if values.nunique(dropna=False) < 2:
        return Column(name, "ignored", "has the same value in every row")
    if pd.api.types.is_bool_dtype(values):
        return Column(name, "category")
    if pd.api.types.is_datetime64_any_dtype(values):
        return Column(name, "date")
    if isinstance(values.dtype, pd.CategoricalDtype):
        return Column(name, "category")
    if pd.api.types.is_numeric_dtype(values):
        return _number(name, values)
    return _words(name, values)


def inspect(
    frame: pd.DataFrame, chosen: abc.Mapping[str, str]
) -> tuple[Column, ...]:
    """Lists every input with the user's role or a detected one."""
    unknown = set(chosen).difference(frame.columns)
    if unknown or not set(chosen.values()).issubset(ROLES):
        raise ValueError(f"Expected roles {ROLES} for columns in the table")
    columns = []
    for name in frame.columns:
        if name in chosen:
            columns.append(Column(name, chosen[name], "set by you"))
        else:
            columns.append(_role(name, frame[name]))
    if all(column.role == "ignored" for column in columns):
        raise ValueError("Expected at least one input that varies")
    return tuple(columns)


def _calendar(name: str, values: pd.Series) -> dict[str, np.ndarray]:
    """Splits a date into the parts that usually matter."""
    dates = read_dates(values)
    parts = {
        "days": (dates - pd.Timestamp(2000, 1, 1)) / pd.Timedelta(days=1),
        "month": dates.dt.month,
        "day": dates.dt.day,
        "weekday": dates.dt.dayofweek,
        "hour": dates.dt.hour,
    }
    return {
        f"{name} {part}": np.asarray(data, dtype=float)
        for part, data in parts.items()
    }


def _phrases(values: pd.Series) -> pd.Series:
    return _filled(values).fillna("")


def _topics(values: pd.Series) -> pipeline.Pipeline | None:
    """Learns word patterns from the training rows of a text column."""
    words = text_features.TfidfVectorizer(
        min_df=3, max_features=2000, sublinear_tf=True
    )
    try:
        width = words.fit_transform(_phrases(values)).shape[1]
    except ValueError:  # No word occurs in three rows.
        return None
    topics = decomposition.TruncatedSVD(min(16, width), random_state=0)
    return pipeline.make_pipeline(words, topics).fit(_phrases(values))


class Encoder(base.TransformerMixin, base.BaseEstimator):
    """Turns raw columns into numbers and categories fixed by training rows."""

    def __init__(self, columns: tuple[Column, ...] = ()):
        self.columns = columns

    def _names(self, role: str) -> list[str]:
        return [item.name for item in self.columns if item.role == role]

    def fit(self, frame: pd.DataFrame, y=None) -> "Encoder":
        """Learns category lists and word patterns without the answers."""
        del y
        self.levels_ = {}
        for name in self._names("category"):
            common = _filled(frame[name]).value_counts().index
            self.levels_[name] = [*map(str, common[:_MOST_LEVELS]), _OTHER]
        self.topics_ = {
            name: _topics(frame[name]) for name in self._names("text")
        }
        return self

    def _category(self, name: str, values: pd.Series) -> pd.Categorical:
        """Groups rare and new values, keeping missing ones missing."""
        filled = _filled(values)
        levels = self.levels_[name]
        known = filled.isin(levels) | filled.isna()
        return pd.Categorical(filled.where(known, _OTHER), categories=levels)

    def _text(self, name: str, values: pd.Series) -> dict[str, np.ndarray]:
        """Adds the length of a text to its learned word patterns."""
        phrases = _phrases(values)
        columns = {
            f"{name} words": phrases.str.split().str.len().to_numpy(float)
        }
        if self.topics_[name] is not None:
            topics = self.topics_[name].transform(phrases)
            for index, column in enumerate(topics.T, start=1):
                columns[f"{name} topic {index}"] = column
        return columns

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Returns float and category columns in a fixed order."""
        columns = {}
        for name in self._names("number"):
            values = frame[name]
            if not pd.api.types.is_numeric_dtype(values):
                values = _numbers(values)
            numbers = values.to_numpy(dtype=float, na_value=np.nan)
            finite = np.isfinite(numbers)
            columns[str(name)] = np.where(finite, numbers, np.nan)
        for name in self._names("date"):
            columns.update(_calendar(name, frame[name]))
        for name in self._names("text"):
            columns.update(self._text(name, frame[name]))
        for name in self._names("category"):
            columns[str(name)] = self._category(name, frame[name])
        return pd.DataFrame(columns, index=range(len(frame)))
