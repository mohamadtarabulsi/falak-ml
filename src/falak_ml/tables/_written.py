# SPDX-License-Identifier: SUL-1.0
"""Finds what people write beside numbers, such as units."""

import re

import pandas as pd

from falak_ml.forecast import _messy_text

# A number and one word behind it, such as 118.3 m2, 1 250 kg or 72 °C. Neither
# 10x20 nor 10h30 is one.
WITH_UNIT = (
    r"^([+−-]?(?:\d{1,3}(?:\s\d{3})+(?:[.,]\d+)?|\d[\d.,'’]*))\s*"
    r"((?![xX×h]\d)[^\W\d_][^\s_]*|[°℃℉][^\s_]*)$"
)


def _units(given: pd.Series) -> pd.Series:
    """Returns the word behind each number, such as kg."""
    return given.str.extract(WITH_UNIT)[1]


def unit(given: pd.Series) -> str:
    """Returns the most common word behind numbers, such as kg, if any."""
    words = _messy_text.each(given, _units).mode()
    return "" if words.empty else str(words.iat[0])


def without(values: pd.Series, word: str) -> pd.Series:
    """Removes the unit behind the numbers of a column."""
    if not word or pd.api.types.is_numeric_dtype(values):
        return values
    behind = rf"\s*{re.escape(word)}\s*$"
    return _messy_text.each(
        values.astype("string"),
        lambda text: text.str.replace(behind, "", regex=True).str.strip(),
    )


def plain(values: pd.Series) -> pd.Series:
    """Removes the most common unit of a column, if it has one."""
    if pd.api.types.is_numeric_dtype(values):
        return values
    return without(values, unit(values.dropna().astype(str)))


def signed(values: pd.Series) -> bool:
    """Returns whether a column has percent signs."""
    if pd.api.types.is_numeric_dtype(values):
        return False
    distinct = values.astype(str).drop_duplicates()
    return bool(distinct.str.contains("%", regex=False).any())


def shares(numbers: pd.Series) -> bool:
    """Returns whether numbers look like 0.15 instead of 15%."""
    given = numbers.dropna()
    return bool(given.abs().le(1).all() and given.mod(1).ne(0).any())
