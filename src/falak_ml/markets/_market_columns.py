# SPDX-License-Identifier: SUL-1.0
"""Reads columns of market data as any vendor writes them."""

from collections.abc import Collection
from collections.abc import Sequence

import pandas as pd

from falak_ml.forecast import _column_roles
from falak_ml.forecast import _messy_text as text

# Seconds since 1970 have ten digits today, and each finer unit three more.
_UNITS = ((1e17, "ns"), (1e14, "us"), (1e11, "ms"), (0, "s"))


def _spaced(name: object) -> set[str]:
    """Reads openInterest, open_interest and OPEN INTEREST alike."""
    words = _column_roles.words(str(name))
    joined = "".join(words)
    whole = {"openinterest": "open interest", "underlyingprice": "price"}
    return {*words, *whole.get(joined, "").split()}


def pick(
    frame: pd.DataFrame, wanted: Sequence[str], banned: Collection[str] = ()
) -> str | None:
    """Returns the column that fits the first of several names.

    Args:
        frame: Table of any vendor.
        wanted: Names, the surest first. All words of one must occur.
        banned: Words that rule a column out.
    """
    columns = {name: _spaced(name) for name in frame}
    for entry in wanted:
        for name, words in columns.items():
            if set(entry.split()) <= words and not words & set(banned):
                return name
    return None


def moments(values: pd.Series, zone: str | None = None) -> pd.Series:
    """Reads dates, also 20261218 and the time since 1970.

    Args:
        values: Column of any vendor.
        zone: Time zone to give times that name one in. They keep their own
            by default.
    """
    if pd.api.types.is_numeric_dtype(values):
        filled = values.dropna()
        if len(filled) and filled.between(1.9e7, 2.2e7).all():
            values = values.astype("Int64").astype("string")
            return pd.to_datetime(values, format="%Y%m%d", errors="coerce")
        size = filled.median() if len(filled) else 0
        unit = next(unit for least, unit in _UNITS if size >= least)
        return pd.to_datetime(values, unit=unit, errors="coerce")
    found = pd.to_datetime(
        values, errors="coerce", format="mixed", dayfirst=text.day_first(values)
    )
    if found.dt.tz is not None:
        found = found.dt.tz_convert(zone) if zone else found
        found = found.dt.tz_localize(None)
    return found


def numbers(values: pd.Series) -> pd.Series:
    """Reads numbers, also with currency signs and commas."""
    if pd.api.types.is_numeric_dtype(values):
        return values.astype(float)
    return text.numbers(values)[0].astype(float)
