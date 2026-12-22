# SPDX-License-Identifier: SUL-1.0
"""Finds what people write beside numbers, such as units."""

import re

import pandas as pd

# A number and one word behind it, such as 118.3 m2 or 45min.
WITH_UNIT = r"^([+-]?\d[\d.,'’]*)\s*([^\W\d_][^\s_]*)$"


def unit(given: pd.Series) -> str:
    """Returns the most common word behind numbers, such as kg, if any."""
    words = given.str.extract(WITH_UNIT)[1].mode()
    return "" if words.empty else str(words.iat[0])


def without(values: pd.Series, word: str) -> pd.Series:
    """Removes the unit behind the numbers of a column."""
    if not word or pd.api.types.is_numeric_dtype(values):
        return values
    text = values.astype("string").str.strip()
    return text.str.replace(rf"\s*{re.escape(word)}$", "", regex=True)


def plain(values: pd.Series) -> pd.Series:
    """Removes the most common unit of a column, if it has one."""
    if pd.api.types.is_numeric_dtype(values):
        return values
    return without(values, unit(values.dropna().astype(str)))


def signed(values: pd.Series) -> bool:
    """Returns whether a column has percent signs."""
    if pd.api.types.is_numeric_dtype(values):
        return False
    return bool(values.astype(str).str.contains("%", regex=False).any())


def shares(numbers: pd.Series) -> bool:
    """Returns whether numbers look like 0.15 instead of 15%."""
    given = numbers.dropna()
    return bool(given.abs().le(1).all() and given.mod(1).ne(0).any())
