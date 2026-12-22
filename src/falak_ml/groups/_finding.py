# SPDX-License-Identifier: SUL-1.0
"""Recognizes series and lists of purchases under any column names."""

import dataclasses

import pandas as pd

from falak_ml.forecast import _auto_plan
from falak_ml.forecast import _column_roles

FEWEST = 20
_CUSTOMERS = set("customer client user member account buyer patient".split())
_OWNERS = (
    {"unique", "series"},
    _CUSTOMERS,
    set("store shop site station location warehouse branch sensor".split()),
    set("product item sku article stock ticker symbol".split()),
)
_LABELS = set("id no nr num number code key name uuid".split())
# A unique number under one of these names is a purchase, not a customer.
_ORDERS = set(
    "order invoice transaction receipt ticket sale purchase payment row line "
    "event index".split()
)


@dataclasses.dataclass(frozen=True)
class Found:
    """Columns that tell several dated rows of one item apart.

    Attributes:
        item: Column that names the customer, store or product.
        time: Column with dates.
        value: Column with the number to follow, or None to count rows.
        combine: How to turn the rows of one day into one, sum or mean. None
            if they are purchases of a customer.
        sure: Whether the name of the column says what it holds.
    """

    item: str
    time: str
    value: str | None
    combine: str | None
    sure: bool = True


def _one_per_row(frame: pd.DataFrame) -> bool:
    """Tells whether a column of names or numbers identifies every row."""
    for name in frame:
        words = set(_column_roles.words(str(name)))
        labels = words & (_LABELS | {"email", *_CUSTOMERS})
        if labels and not words & _ORDERS and frame[name].is_unique:
            return True
    return False


def _owners(frame: pd.DataFrame) -> list[str]:
    """Lists the columns that name an item, customers first."""
    found = []
    for known in _OWNERS:
        for name in frame:
            words = set(_column_roles.words(str(name)))
            if words & known and words <= known | _LABELS:
                found.append(name)
    return found


def _item(frame: pd.DataFrame) -> tuple[str | None, bool]:
    """Picks the column to group, and says whether its name fits."""
    owners = [name for name in _owners(frame) if frame[name].duplicated().any()]
    many = [name for name in owners if frame[name].nunique() >= FEWEST]
    if owners:
        return (many or owners)[0], True
    try:
        series = _column_roles.find(frame).series
    except ValueError:
        return None, False
    return (series[0] if len(series) == 1 else None), False


def _dated(frame: pd.DataFrame, item, time, value) -> tuple | None:
    """Finds one column of dates and one of numbers, or None."""
    try:
        roles = _column_roles.find(frame, time, value, item)
    except ValueError:
        return None
    if not isinstance(roles.date, str) or not isinstance(roles.target, str):
        return None
    if pd.api.types.is_numeric_dtype(_column_roles.typed(frame[roles.date])):
        return None
    return roles.date, roles.target


def _combine(frame: pd.DataFrame, item: str, target: str) -> str | None:
    """Chooses how the rows of a day become one, except for a customer."""
    if set(_column_roles.words(item)) & _CUSTOMERS:
        return None
    values = _column_roles.typed(frame[target]).to_frame("y")
    return _auto_plan.combination([target], values)[0]


def find(
    frame: pd.DataFrame,
    item: str | None,
    time: str | None,
    value: str | None,
) -> Found | None:
    """Fills in the columns that the user left open.

    Args:
        frame: Source table.
        item: Column that names the items, if known.
        time: Column with dates, if known.
        value: Column with the number to follow, if known.

    Returns:
        The columns, or None if every row is an item of its own.
    """
    if not all(isinstance(name, str) for name in frame):
        return None
    sure = True
    if item is None:
        item, sure = (None, sure) if _one_per_row(frame) else _item(frame)
    if item is None or not frame[item].duplicated().any():
        return None
    dated = _dated(frame, item, time, value)
    if dated is None:
        return None
    date, target = dated
    if target == _column_roles.COUNT and target not in frame:
        return Found(item, date, None, "sum", sure)
    return Found(item, date, target, _combine(frame, item, target), sure)
