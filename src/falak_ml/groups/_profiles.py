# SPDX-License-Identifier: SUL-1.0
"""Measures what sets each group apart from all other rows."""

from collections import abc

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.feature_extraction import text as text_features

from falak_ml.groups import _scales
from falak_ml.tables import _columns
from falak_ml.tables import _encoding

FIELDS = "group column level inside outside times strength".split()
_MOST_WORDS = 200
# A difference must be visible and far larger than chance explains.
_VISIBLE = 0.5
_ERRORS = 4


def _strength(inside: np.ndarray, outside: np.ndarray, spread: float) -> float:
    """Returns the difference in standard deviations, or 0 if it may be luck."""
    if min(len(inside), len(outside)) < 2 or not spread:
        return 0.0
    gap = inside.mean() - outside.mean()
    error = np.sqrt(
        inside.var() / len(inside)
        + outside.var() / len(outside)
        + spread**2 / len(inside) ** 2
    )
    clear = abs(gap) >= max(_VISIBLE * spread, _ERRORS * error)
    return float(gap / spread) if clear else 0.0


def _typical(values: np.ndarray, others: np.ndarray) -> tuple[float, float]:
    """Returns averages without the outer tenths, or plain ones if equal."""
    inner = [float(stats.trim_mean(part, 0.1)) for part in (values, others)]
    if inner[0] != inner[1]:
        return inner[0], inner[1]
    return float(values.mean()), float(others.mean())


def _times(inside: float, outside: float) -> float:
    """Returns how many times larger the first value is, if that is defined."""
    return inside / outside if outside > 0 else float("nan")


def _number(
    name: str, inputs: pd.DataFrame, labels: np.ndarray
) -> abc.Iterator[tuple]:
    """Compares a number between each group and the rest."""
    values = inputs[name].to_numpy(dtype=float)
    given = np.isfinite(values)
    values, labels = values[given], labels[given]
    if not values.size:
        return
    scaled = _scales.Number.fit(name, inputs).read(inputs)[given, 0]
    for group in np.unique(labels):
        own = labels == group
        strength = _strength(scaled[own], scaled[~own], scaled.std())
        if strength:
            inside, outside = _typical(values[own], values[~own])
            # A ratio means nothing for values around zero.
            times = _times(inside, outside) if values.min() >= 0 else np.nan
            yield group, "", inside, outside, times, strength


def _marks(
    marks: np.ndarray, levels: abc.Sequence[str], labels: np.ndarray
) -> abc.Iterator[tuple]:
    """Compares how often each level occurs in each group and the rest.

    Reports the level that is most over-represented, or else the one that is
    missing most.
    """
    spreads = marks.std(axis=0)
    for group in np.unique(labels):
        own = labels == group
        found = [
            _strength(marks[own, place], marks[~own, place], spread)
            for place, spread in enumerate(spreads)
        ]
        place = int(np.argmax(found))
        if not found[place]:
            place = int(np.argmin(found))
        if found[place]:
            inside = float(marks[own, place].mean())
            outside = float(marks[~own, place].mean())
            times = _times(inside, outside)
            yield group, levels[place], inside, outside, times, found[place]


def _words(values: pd.Series) -> tuple[np.ndarray, list[str]]:
    """Marks which rows mention each common word."""
    counter = text_features.CountVectorizer(
        binary=True, max_features=_MOST_WORDS, stop_words="english"
    )
    marks = counter.fit_transform(values.fillna("").astype(str))
    return marks.toarray().astype(float), list(counter.get_feature_names_out())


def _compare(item, rows, inputs, labels) -> abc.Iterator[tuple]:
    """Chooses how to compare a column by its role."""
    name = str(item.name)
    if item.role == "category":
        scale = _scales.Category.fit(name, inputs)
        marks = (scale.read(inputs) > 0).astype(float)
        yield from _marks(marks, [*scale.levels, "(other)"], labels)
    elif item.role == "text":
        marks, levels = _words(rows[item.name])
        yield from _marks(marks, levels, labels)
    elif item.role == "date":
        yield from _number(f"{name} days", inputs, labels)
    else:
        yield from _number(name, inputs, labels)


def differences(
    rows: pd.DataFrame, columns: abc.Iterable[_columns.Column], labels
) -> pd.DataFrame:
    """Lists the clear differences of each group, strongest first.

    Args:
        rows: One row per item with the original columns.
        columns: Columns to compare with their roles.
        labels: Group of each row.
    """
    columns = tuple(item for item in columns if item.role != "ignored")
    labels = np.asarray(labels)
    inputs = _encoding.Encoder(columns).fit(rows).transform(rows)
    found = []
    for item in columns:
        for group, *values in _compare(item, rows, inputs, labels):
            found.append((group, item.name, *values))
    table = pd.DataFrame(found, columns=FIELDS)
    order = table["strength"].abs().sort_values(ascending=False, kind="stable")
    table = table.loc[order.index].sort_values("group", kind="stable")
    return table.reset_index(drop=True)
