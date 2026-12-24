# SPDX-License-Identifier: SUL-1.0
"""Turns the columns of a table into numbers and categories for models."""

from collections import abc
import copy
import itertools

import numpy as np
import pandas as pd
from sklearn import pipeline

from falak_ml.tables import _columns
from falak_ml.tables import _media_cells
from falak_ml.tables import _media_heads
from falak_ml.tables import _media_photos
from falak_ml.tables import _patterns

_HEADS = {
    "words": _media_heads.WordHead,
    "vectors": _media_heads.VectorHead,
}
# Histogram trees accept at most 255 categories including missing ones.
_MOST_LEVELS = 250
_OTHER = "(other)"
# Ways to write yes and no. Excel, databases and Python each use another one.
_YES = ("true", "yes", "y", "t", "1")
_NO = ("false", "no", "n", "f", "0")
# Patterns per column that matter even to models that pay for every column.
_MAIN_PATTERNS = 10


def _spelling(name: str, index: int) -> str:
    return f"{name} spelling {index}"


def _unused(name: str, taken: abc.Container[str]) -> str:
    """Returns the name, or one with a number behind it if it is taken."""
    counted = (f"{name} ({count})" for count in itertools.count(2))
    return (
        name
        if name not in taken
        else next(other for other in counted if other not in taken)
    )


def _spelled(levels: list[str]) -> dict[str, str]:
    """Returns the category for each way to write it, in small letters.

    If two categories say yes and no, all other words for these count, too.
    """
    # The most common spelling comes first and wins.
    alike = {level.casefold(): level for level in reversed(levels)}
    words = alike.keys() - {_OTHER}
    pair = [words.intersection(kinds) for kinds in (_YES, _NO)]
    if len(words) != 2 or not all(pair):
        return alike
    for kinds, (word,) in zip((_YES, _NO), pair):
        alike |= dict.fromkeys(kinds, alike[word])
    return alike


def minor(columns: abc.Iterable[_columns.Column]) -> tuple[str, ...]:
    """Names the encoded columns that add little to the main ones."""
    return tuple(
        _spelling(column.name, index)
        for column in columns
        if column.role == "category"
        for index in range(_MAIN_PATTERNS + 1, _patterns.MOST + 1)
    )


def _calendar(name: str, dates: pd.Series) -> dict[str, np.ndarray]:
    """Splits a date into the parts that usually matter."""
    parts = {
        "days": (dates - pd.Timestamp(2000, 1, 1)) / pd.Timedelta(1, "D"),
        "month": dates.dt.month,
        "day": dates.dt.day,
        "weekday": dates.dt.day_of_week,
        "hour": dates.dt.hour,
    }
    return {
        f"{name} {part}": np.asarray(data, dtype=float)
        for part, data in parts.items()
    }


def _finite(values: pd.Series) -> np.ndarray:
    """Returns numbers with NaN for gaps and for infinite values."""
    numbers = values.to_numpy(dtype=float, na_value=np.nan)
    return np.where(np.isfinite(numbers), numbers, np.nan)


def _distinct(values: pd.Series) -> tuple[np.ndarray, pd.Series]:
    """Returns the place of each cell among the different ones, and these.

    Reading each different name once is much faster. Python takes 1, 1.0 and
    True for the same cell, though they are written differently, so columns
    with such a mix keep every cell.
    """
    kind = pd.api.types.infer_dtype(values, skipna=True)
    if kind not in ("string", "integer", "floating", "boolean"):
        return np.arange(len(values)), values.reset_index(drop=True)
    places, different = pd.factorize(values, use_na_sentinel=False)
    return places, pd.Series(different)


def _looks(name: str, values: pd.Series) -> dict[str, np.ndarray]:
    """Returns the size and the colors of photos."""
    looks = _media_cells.stacked(values, "looks")
    if looks is None:
        looks = np.full((len(values), len(_media_photos.LOOKS)), np.nan)
    return {
        f"{name} {label}": column.astype(float)
        for label, column in zip(_media_photos.LOOKS, looks.T)
    }


def _phrases(values: pd.Series) -> list[str]:
    """Returns text without gaps, also from documents that were read."""
    if _media_cells.holds_cells(values):
        return [cell.words or "" for cell in values]
    return _columns.plain_text(values).fillna("").tolist()


def _sources(role: str, values: pd.Series) -> dict:
    """Lists what a text, document or photo offers to learn from."""
    found = {} if role == "image" else {"words": _phrases(values)}
    if _media_cells.holds_cells(values):
        vectors = _media_cells.stacked(values, "vector")
        if vectors is not None:
            found["vectors"] = vectors
    return found


class Encoder:
    """Turns raw columns into numbers and categories fixed by training rows.

    Attributes:
        columns: Inputs with their roles.
        made: Names of the results by input, known after learning.
    """

    def __init__(self, columns: tuple[_columns.Column, ...] = ()):
        self.columns = columns
        self.made: dict[str, list[str]] = {}
        self._levels: dict[str, list[str]] = {}
        self._heads: dict[str, dict] = {}
        self._spellings: dict[str, pipeline.Pipeline] = {}
        self._label = "prediction"
        # Models saved by version 0.9.0 or earlier learned without it.
        self._renames = True

    def without(self, name: str) -> "Encoder":
        """Returns an encoder that leaves one input out."""
        fewer = copy.copy(self)
        fewer.columns = tuple(i for i in self.columns if i.name != name)
        for part in ("made", "_levels", "_heads", "_spellings"):
            kept = {k: v for k, v in getattr(self, part).items() if k != name}
            setattr(fewer, part, kept)
        return fewer

    def _learn_levels(self, frame: pd.DataFrame) -> None:
        for item in self.columns:
            if item.role == "category":
                filled = _columns.plain_text(frame[item.name])
                levels = _columns.common(filled).index[:_MOST_LEVELS]
                self._levels[item.name] = [*map(str, levels), _OTHER]

    def _learn_spellings(self, frame: pd.DataFrame) -> None:
        """Compares the names of columns with more of them than levels.

        Where each name has a level, spelling adds little and costs time.
        """
        for item in self.columns:
            if item.role != "category":
                continue
            names = _columns.plain_text(frame[item.name]).fillna("")
            patterns = None
            if names.nunique() > _MOST_LEVELS:
                patterns = _patterns.learn(names)
            if patterns is not None:
                self._spellings[item.name] = patterns

    def fit(self, frame: pd.DataFrame) -> "Encoder":
        """Learns categories and topics of texts without any answers."""
        self._learn_levels(frame)
        self._label = "topic"
        for item in self.columns:
            if item.role == "text":
                topics = _media_heads.TopicHead(_phrases(frame[item.name]))
                self._heads[item.name] = {"words": topics}
        return self

    def learn(
        self,
        frame: pd.DataFrame,
        targets: np.ndarray,
        groups: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Learns from rows with answers and returns their inputs.

        Args:
            frame: Training rows.
            targets: One column per class, or the number to predict.
            groups: Whole numbers. Rows with the same one stay together when
                texts and photos are turned into predictions.
        """
        self._learn_levels(frame)
        self._learn_spellings(frame)
        learned = {}
        for item in self.columns:
            if item.role in _columns.MEDIA:
                heads, found = {}, []
                sources = _sources(item.role, frame[item.name])
                for kind, source in sources.items():
                    heads[kind] = _HEADS[kind]()
                    found.append(heads[kind].learn(source, targets, groups))
                self._heads[item.name] = heads
                learned[item.name] = found
        return self._table(frame, learned)

    def transform(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Returns float and category columns in a fixed order."""
        learned = {}
        for item in self.columns:
            if item.role in _columns.MEDIA:
                sources = _sources(item.role, frame[item.name])
                learned[item.name] = [
                    (
                        head.predict(sources[kind])
                        if kind in sources
                        else head.gaps(len(frame))
                    )
                    for kind, head in self._heads[item.name].items()
                ]
        return self._table(frame, learned)

    def _table(self, frame: pd.DataFrame, learned: dict) -> pd.DataFrame:
        """Joins the results of all inputs, numbers first."""
        ordered = [
            item
            for role in _columns.ROLES
            for item in self.columns
            if item.role == role
        ]
        columns = {}
        for item in ordered:
            if item.role == "ignored":
                continue
            made = self._results(item, frame[item.name])
            found = [
                column
                for part in learned.get(item.name, ())
                for column in part.T
            ]
            for index, values in enumerate(found, start=1):
                made[f"{item.name} {self._label} {index}"] = values
            made = self._apart(item, made, columns)
            self.made[item.name] = list(made)
            columns.update(made)
        return pd.DataFrame(columns, index=range(len(frame)))

    def _apart(self, item: _columns.Column, made: dict, taken: dict) -> dict:
        """Renames results that are called like another input.

        The month of a column called delivery would replace one that is called
        delivery month.
        """
        if not getattr(self, "_renames", False):
            return made
        others = {str(i.name) for i in self.columns if i is not item}
        return {
            _unused(name, others | taken.keys()): values
            for name, values in made.items()
        }

    def _results(self, item: _columns.Column, values: pd.Series) -> dict:
        """Reads one input, except for what was learned from the answers."""
        name = str(item.name)
        if item.role == "number":
            return {name: _finite(_columns.read(item, values))}
        if item.role == "date":
            return _calendar(name, _columns.read(item, values))
        if item.role == "category":
            return self._names(item.name, values)
        if item.role == "image":
            seen = "vectors" in self._heads[item.name]
            return {} if seen else _looks(name, values)
        lengths = [len(text.split()) for text in _phrases(values)]
        return {f"{name} words": np.array(lengths, dtype=float)}

    def _names(self, name: str, values: pd.Series) -> dict:
        """Returns a category and, if there are many, how it is spelled."""
        rows, different = _distinct(values)
        filled = _columns.plain_text(different)
        found = {str(name): self._category(name, filled).take(rows)}
        if name in self._spellings:
            places = _patterns.place(self._spellings[name], filled.fillna(""))
            for index, column in enumerate(places[rows].T, start=1):
                found[_spelling(name, index)] = column
        return found

    def unknown(self, name: str, filled: pd.Series) -> np.ndarray:
        """Finds words that no training row had, unless some were left out."""
        levels = self._levels.get(name, [])
        if not 1 < len(levels) <= _MOST_LEVELS:
            return np.zeros(len(filled), dtype=bool)
        return self._category(name, filled) == _OTHER

    def _category(self, name: str, filled: pd.Series) -> pd.Categorical:
        """Groups rare and new values, keeping missing ones missing.

        A value that differs from a known one only in case counts as that one.
        CSV files from Excel hold TRUE, for example, its own files True and
        databases 1 or t.
        """
        levels = self._levels[name]
        spelled = filled.str.casefold().map(_spelled(levels))
        found = filled.where(filled.isin(levels), spelled)
        known = found.notna() | filled.isna()
        return pd.Categorical(found.where(known, _OTHER), categories=levels)
