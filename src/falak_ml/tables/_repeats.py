# SPDX-License-Identifier: SUL-1.0
"""Finds rows that are copies, and columns that name who a row is about."""

import numpy as np
import pandas as pd

from falak_ml.tables import _folds
from falak_ml.tables import _media_copies

# Copies are told from chance by this many pairs, and by this many times more
# pairs than the two most varied columns would give by themselves.
_PAIRS = 5
_TIMES = 5
# Fewer copies than this part of the rows hardly change a score.
_SHARE = 0.02
# A column names units if it has this many values with two rows each.
_UNITS = 20
_ROWS = 2
# Another column hardly changes inside a unit below this part of its spread,
# judged for the columns with the most values, by some rows and columns.
_SPREAD = 0.1
_TRIED = 5
_MOST_ROWS = 10_000
_MOST_COLUMNS = 50


def _numbered(frame: pd.DataFrame) -> pd.DataFrame:
    """Turns every column into whole numbers, equal for equal cells."""
    return pd.DataFrame(
        {
            place: pd.factorize(frame.iloc[:, place])[0]
            for place in range(frame.shape[1])
        }
    )


def _whole(values: pd.Series) -> bool:
    """Tells whether a column can name something, which 3.7 can't."""
    if not pd.api.types.is_float_dtype(values):
        return True
    return bool(values.dropna().mod(1).eq(0).all())


def _numbering(frame: pd.DataFrame) -> list:
    """Names columns such as an order number, which differ in every row."""
    return [
        name
        for name in frame
        if _whole(frame[name]) and not frame[name].duplicated().any()
    ]


def copies(frame: pd.DataFrame, target: np.ndarray) -> np.ndarray | None:
    """Numbers equal rows, or returns nothing if there are hardly any.

    Args:
        frame: Inputs that are used.
        target: Encoded answer of each row. Copies share it.

    Returns:
        One number per row, the same for copies of each other.
    """
    for name in frame.select_dtypes("number"):
        if frame[name].duplicated(keep=False).mean() <= _SHARE:
            return None
    codes = _numbered(frame)
    alike = sorted(
        float(codes[name].value_counts(normalize=True).pow(2).sum())
        for name in codes
    )
    codes["answer"] = pd.factorize(target)[0]
    numbers = codes.groupby(list(codes), sort=False).ngroup().to_numpy()
    sizes = np.bincount(numbers)
    pairs = (sizes * (sizes - 1) / 2).sum()
    chance = len(frame) * (len(frame) - 1) / 2 * np.prod(alike[:2])
    share = sizes[sizes > 1].sum() / len(frame)
    if len(alike) < 2 or share <= _SHARE or pairs <= _PAIRS + _TIMES * chance:
        return None
    return numbers


def together(
    frame: pd.DataFrame,
    codes: np.ndarray,
    classes: bool,
    groups: pd.Series | None,
    folds: int,
) -> tuple[np.ndarray | None, tuple[str, ...]]:
    """Numbers equal rows so that no test holds a copy of a training row.

    Args:
        frame: Inputs that are used.
        codes: Encoded answer of each row.
        classes: Whether answers are class positions.
        groups: Rows that belong together for another reason.
        folds: Number of test blocks.

    Returns:
        One number per row, or nothing if no copies have to be kept apart, and
        what to tell the user.
    """
    apart = _numbering(frame)
    found = copies(frame.drop(columns=apart), codes)
    if found is None or (groups is not None and groups.isna().any()):
        return None, ()
    sizes = np.bincount(found)
    count = sizes[sizes > 1].sum()
    names = ", ".join(map(str, apart))
    but = f" apart from {names}" if apart else ""
    start = f"{count:,} of {len(found):,} rows equal another row{but}. "
    if groups is not None:
        found = _media_copies.joined(groups, found)
    if not _folds.separable(found, codes if classes else None, folds):
        return None, (
            f"{start}They are too many to keep on one side of each test, so "
            "the scores may be too good for new rows.",
        )
    return found, (
        f"{start}Was the file exported or joined twice? Copies were kept on "
        "one side of each test, as a model that has seen one looks too good.",
    )


def _alike(values: pd.Series, units: pd.Series) -> float:
    """Returns how often two rows of the same unit hold the same."""
    sizes = pd.DataFrame({"unit": units, "value": values})
    same = sizes.groupby(["unit", "value"]).size()
    every = units.value_counts()
    return (same * (same - 1)).sum() / (every * (every - 1)).sum()


def _settled(values: pd.Series, codes: pd.Series, units: pd.Series) -> bool:
    """Tells whether a column that varies hardly does so inside a unit."""
    if codes.nunique() < 2:
        return False
    if pd.api.types.is_bool_dtype(values):
        values = codes
    if pd.api.types.is_numeric_dtype(values):
        inside = values - values.groupby(units).transform("mean")
        free = max(len(values) - units.nunique(), 1)
        if inside.pow(2).sum() / free < _SPREAD * values.var():
            return True
    changes = 1 - _alike(codes, units)
    return changes < _SPREAD * (1 - _alike(codes, codes * 0))


def unit(frame: pd.DataFrame) -> str | None:
    """Names a column that tells who or what several rows are about.

    Rows of one customer look alike: another column hardly changes inside it.

    Args:
        frame: Inputs with numbers, dates and words.
    """
    codes = _numbered(frame)
    counts = codes.nunique()
    fits = (counts >= _UNITS) & (len(codes) >= _ROWS * counts)
    names = counts[fits].sort_values(ascending=False, kind="stable").index
    found, most = None, 0
    for place in [x for x in names if _whole(frame.iloc[:, x])][:_TRIED]:
        units = codes[place]
        if len(units) > _MOST_ROWS:
            part = int(counts[place] * _MOST_ROWS / len(units))
            units = units[units < max(part, _UNITS)]
        rows = units.index
        held = sum(
            _settled(frame.iloc[rows, other], codes.loc[rows, other], units)
            for other in codes.columns[:_MOST_COLUMNS]
            if other != place
        )
        if held > most:
            found, most = frame.columns[place], held
    return found
