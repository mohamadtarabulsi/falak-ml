# SPDX-License-Identifier: SUL-1.0
"""Decides how to read each input column and turns it into model inputs."""

from collections import abc
import copy
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _messy_text
from falak_ml.tables import _media_cells
from falak_ml.tables import _media_heads
from falak_ml.tables import _media_photos
from falak_ml.tables import _media_texts

# Results are ordered by role in this order.
ROLES = (
    "number",
    "date",
    "text",
    "document",
    "image",
    "category",
    "ignored",
)
MEDIA = ("image", "document", "text")
_FILES = ("image", "document")
BLANK = _media_cells.BLANK
_HEADS = {
    "words": _media_heads.WordHead,
    "vectors": _media_heads.VectorHead,
}
# Histogram trees accept at most 255 categories including missing ones.
_MOST_LEVELS = 250
_OTHER = "(other)"
_SAMPLE = 1000
_MARKS = r"[,\s$€£%]"
_PLAIN = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?"
_PADDED = r"0\d+"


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
        if _media_cells.holds_objects(frame[name]):
            continue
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
    # Trying to read many long texts as dates would be slow.
    some = read(given.iloc[:: len(given) // _SAMPLE + 1]).notna().mean()
    return some > 0.5 and read(given).notna().mean() >= _media_cells.MOSTLY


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


def _sentences(given: pd.Series) -> bool:
    """Returns whether texts have at least four words on average."""
    if _media_texts.dense(" ".join(given.head(100))):
        return given.str.len().mean() >= 8
    return given.str.count(r"\s+").mean() >= 3


def _words(name: str, values: pd.Series) -> Column:
    """Tells numbers, dates, categories, sentences and row IDs apart."""
    filled = _filled(values)
    if not _padded(filled) and _parsed(filled, _numbers):
        return Column(name, "number", "was stored as text")
    if _parsed(filled, read_dates):
        return Column(name, "date", "was stored as text")
    given = filled.dropna()
    distinct = given.nunique()
    if _sentences(given) and distinct > len(given) / 4:
        return Column(name, "text")
    if distinct > 20 and distinct > 0.95 * len(given):
        return Column(name, "ignored", "has a different value in every row")
    return Column(name, "category")


def _role(name: str, values: pd.Series, files: bool) -> Column:
    """Chooses the role of one column from its values alone."""
    media = _media_cells.role(values) if files else None
    if media is not None:
        return Column(name, media)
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
    frame: pd.DataFrame,
    chosen: abc.Mapping[str, str],
    files: bool = False,
) -> tuple[Column, ...]:
    """Lists every input with the user's role or a detected one.

    Args:
        frame: Input columns.
        chosen: Roles set by the user.
        files: Whether photos and documents will be opened.
    """
    allowed = [role for role in ROLES if files or role not in _FILES]
    unknown = set(chosen).difference(frame.columns)
    if unknown or not set(chosen.values()).issubset(allowed):
        raise ValueError(f"Expected roles {allowed} for columns in the table")
    columns = []
    for name in frame.columns:
        if name in chosen:
            columns.append(Column(name, chosen[name], "set by you"))
        else:
            columns.append(_role(name, frame[name], files))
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


def _finite(values: pd.Series) -> np.ndarray:
    """Returns numbers with NaN for gaps and for infinite values."""
    if not pd.api.types.is_numeric_dtype(values):
        values = _numbers(values)
    numbers = values.to_numpy(dtype=float, na_value=np.nan)
    return np.where(np.isfinite(numbers), numbers, np.nan)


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
    return _filled(values).fillna("").tolist()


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

    def __init__(self, columns: tuple[Column, ...] = ()):
        self.columns = columns
        self.made: dict[str, list[str]] = {}
        self._levels: dict[str, list[str]] = {}
        self._heads: dict[str, dict] = {}
        self._label = "prediction"

    def without(self, name: str) -> "Encoder":
        """Returns an encoder that leaves one input out."""
        fewer = copy.copy(self)
        fewer.columns = tuple(i for i in self.columns if i.name != name)
        for part in ("made", "_levels", "_heads"):
            kept = {k: v for k, v in getattr(self, part).items() if k != name}
            setattr(fewer, part, kept)
        return fewer

    def _learn_levels(self, frame: pd.DataFrame) -> None:
        for item in self.columns:
            if item.role == "category":
                filled = _filled(frame[item.name])
                common = filled.value_counts().index[:_MOST_LEVELS]
                self._levels[item.name] = [*map(str, common), _OTHER]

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
        learned = {}
        for item in self.columns:
            if item.role in MEDIA:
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
            if item.role in MEDIA:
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
            item for role in ROLES for item in self.columns if item.role == role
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
            self.made[item.name] = list(made)
            columns.update(made)
        return pd.DataFrame(columns, index=range(len(frame)))

    def _results(self, item: Column, values: pd.Series) -> dict:
        """Reads one input, except for what was learned from the answers."""
        name = str(item.name)
        if item.role == "number":
            return {name: _finite(values)}
        if item.role == "date":
            return _calendar(name, values)
        if item.role == "category":
            return {name: self._category(item.name, values)}
        if item.role == "image":
            seen = "vectors" in self._heads[item.name]
            return {} if seen else _looks(name, values)
        lengths = [len(text.split()) for text in _phrases(values)]
        return {f"{name} words": np.array(lengths, dtype=float)}

    def _category(self, name: str, values: pd.Series) -> pd.Categorical:
        """Groups rare and new values, keeping missing ones missing."""
        filled = _filled(values)
        levels = self._levels[name]
        known = filled.isin(levels) | filled.isna()
        return pd.Categorical(filled.where(known, _OTHER), categories=levels)
