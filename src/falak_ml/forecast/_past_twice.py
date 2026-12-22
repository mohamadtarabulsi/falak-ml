# SPDX-License-Identifier: SUL-1.0
"""Finds outcomes that a table holds several times."""

import re

import numpy as np
import pandas as pd

from falak_ml.forecast import _past_columns
from falak_ml.forecast._past_words import amount
from falak_ml.forecast._past_words import plural
from falak_ml.forecast._past_words import TOTAL

# Share of the dates on which a label has to be the total of the others.
_MOST = 0.9
# Dates that show it if the label has another name.
_SHOWN = 5
# Chance that equal sales look like days that were exported twice.
_CHANCE = 0.01
# Rows that weigh as much as the variety of values in how likely copies are.
_PRIOR = 10
# Share of the outcomes that can have been corrected later.
_CORRECTED = 0.2
_KEYS = ["item", "ds"]


def _labels(rows: pd.DataFrame, keys: list[str], name: str) -> pd.DataFrame:
    """Compares each label with the sum of all others on the same date."""
    values = rows.groupby([*keys, name])["actual"].sum().reset_index()
    groups = values.assign(sold=values["actual"] != 0).groupby(keys)
    rest = groups["actual"].transform("sum") - values["actual"]
    others = groups["sold"].transform("sum") - (values["actual"] != 0)
    return values.assign(
        equal=np.isclose(values["actual"], rest, rtol=1e-3, atol=0),
        most=values["actual"] >= _MOST * rest,
        others=others,
    )


def _total(rows: pd.DataFrame, keys: list[str], name: str) -> str | None:
    """Finds the label that is the total of all others in a column."""
    values = _labels(rows, keys, name)
    values = values[values["others"] > 0]
    for label, share in values.groupby(name)["most"].mean().items():
        if share >= _MOST and re.fullmatch(TOTAL, str(label).strip().lower()):
            return label
    # Two equal labels can't show which one is the total.
    equal = values[values["others"] > 1].groupby(name)["equal"]
    sure = equal.mean()[(equal.mean() >= _MOST) & (equal.size() >= _SHOWN)]
    return None if sure.empty else sure.index[0]


def without_parts(
    known: pd.DataFrame, split: pd.DataFrame, notes: list[str], what: str
) -> pd.DataFrame:
    """Keeps only the total where a table has it beside its parts.

    Args:
        known: Outcomes with item, ds and actual.
        split: Columns that name the parts, such as the products of a store,
            for the same rows.
        notes: Receives a sentence about each total.
        what: Word for the rows, such as actuals.

    Returns:
        The outcomes to add up.
    """
    names = {name: f"part {name}" for name in split}
    parts = {
        part: _past_columns.labels(split, (name,))
        for name, part in names.items()
    }
    rows = known.assign(**parts)
    for name, part in names.items():
        others = [other for other in names.values() if other != part]
        keys = ["item", "ds", *others]
        label = _total(rows, keys, part)
        if label is None:
            continue
        total = rows[part] == label
        whole = total.groupby([rows[key] for key in keys]).transform("any")
        rows = rows[total | ~whole]
        notes.append(
            f"Used only the {what} whose {name} is {label}, since they are "
            "the sum of the others"
        )
    return known.loc[rows.index]


def _repeated(rows: pd.DataFrame) -> pd.Series:
    """Counts how often each day is in the table as a whole.

    Args:
        rows: Each different row once with its day, item, actual and copies.

    Returns:
        The number of times by day. It is one for a day that may just have a
        few equal sales.
    """
    same = rows.groupby(["item", "actual"])["day"].transform("size")
    alike = (same / rows.groupby("item")["day"].transform("size")).mean()
    table = rows.groupby("day")["copies"].agg(times=np.gcd.reduce, rows="size")
    whole = table["times"] > 1
    other = rows.loc[~rows["day"].map(whole), "copies"] > 1
    # Equal values are likely where values repeat, or where copies are common.
    alike = (other.sum() + _PRIOR * alike) / (len(other) + _PRIOR)
    run = (~whole).cumsum()
    runs = table.where(whole, 0).groupby(run)
    chance = len(table) * alike ** runs["rows"].transform("sum")
    # A single day can hold a few orders that were typed in twice.
    long = whole.groupby(run).transform("sum") > 1
    times = runs["times"].transform(np.gcd.reduce)
    return times.where(whole & long & (chance < _CHANCE), 1)


def once(
    known: pd.DataFrame, frame: pd.DataFrame, notes: list[str]
) -> pd.DataFrame:
    """Uses days once that a file holds several times, and tells of copies.

    A few equal rows can be separate sales. If all rows of several days are
    there twice, the file was exported twice.

    Args:
        known: Outcomes with item, ds and actual.
        frame: The table as it was read, with the same rows.
        notes: Receives a sentence about copies.
    """
    filled = known.dropna(subset=["ds", "actual"])
    frame = frame.loc[filled.index]
    if not frame.duplicated().any():
        return known
    code = frame.groupby(list(frame), dropna=False, sort=False).ngroup()
    copies = code.map(code.value_counts())
    rows = filled.assign(day=filled["ds"].dt.normalize(), copies=copies)
    times = _repeated(rows[~code.duplicated()])
    kept = code.groupby(code).cumcount() < copies / rows["day"].map(times)
    again = times.index[times > 1]
    if len(again):
        days, left = plural(len(again), "day"), plural(sum(~kept), "row")
        notes.append(
            f"The actuals hold all rows of {days} from {again[0]:%Y-%m-%d} to "
            f"{again[-1]:%Y-%m-%d} more than once, as after a second export. "
            f"Counted them once and left out {left}"
        )
    if extra := int(code[kept].duplicated().sum()):
        rows = plural(extra, "row")
        notes.append(
            f"Counted {rows} of the actuals although an equal row is there, "
            "since both can be real sales. Remove the copies if a file was "
            "exported twice"
        )
    return known.drop(index=filled.index[~kept])


def _corrected(table: pd.DataFrame, known: pd.DataFrame, notes: list[str]):
    """Keeps the value of the latest forecast where outcomes were corrected.

    Returns:
        The outcomes, unchanged if forecasts of one moment have different ones
        or if too many change to be corrections.
    """
    if "made" not in table and "ahead" not in table:
        return known
    order = table["made"] if "made" in table else -table["ahead"]
    order = order.loc[known.index]
    if known.assign(order=order).duplicated([*_KEYS, "order"]).any():
        return known
    known = known.loc[order.sort_values(kind="stable").index]
    old = known.duplicated(_KEYS, keep="last")
    count = len(known[old].drop_duplicates(_KEYS))
    if count > _CORRECTED * (~old).sum():
        return known
    dates = plural(count, "date")
    notes.append(
        f"The actual value of {dates} differs between forecasts made at "
        "different times. Used the one beside the latest forecast"
    )
    return known[~old].sort_index()


def _check_clash(known: pd.DataFrame, apart: bool) -> None:
    """Stops if one item and date has different outcomes."""
    clash = known[known.duplicated(_KEYS, keep=False)]
    if clash.empty:
        return
    item, ds = clash[_KEYS].iloc[0]
    same = clash[(clash["item"] == item) & (clash["ds"] == ds)]
    first, second = same["actual"].iloc[:2]
    advice = (
        'Pass combine="sum" to add them up, as for sales, or combine="mean" '
        'or "last"'
        if apart
        else "Name the column that tells them apart, such as the store, with "
        "item="
    )
    raise ValueError(
        f"{item} has several actual values for {ds:%Y-%m-%d}, such as "
        f"{amount(first)} and {amount(second)}. {advice}"
    )


def outcomes(table: pd.DataFrame, notes: list[str]) -> pd.DataFrame:
    """Keeps one outcome per item and date, or says which ones clash.

    Args:
        table: Outcomes with item, ds and actual, and the forecasts beside
            them if they are in the same table.
        notes: Receives a sentence if some outcomes are left out.
    """
    kept = [*_KEYS, "actual"]
    kept += [name for name in ("available", "price") if name in table]
    known = table[kept].dropna(subset=["ds", "actual"])
    apart = "forecast" not in table
    if known.empty:
        advice = "" if apart else ", or pass a second table with it"
        raise ValueError(
            "No row has both a date and an actual value. Fill in what "
            f"happened{advice}"
        )
    again = known.duplicated([*_KEYS, "actual"])
    known = known[~again]
    if not apart and known.duplicated(_KEYS).any():
        known = _corrected(table, known, notes)
    _check_clash(known, apart)
    if apart and again.any() and "available" not in table:
        count = plural(int(again.sum()), "row")
        notes.append(
            f"Left out {count} of the actuals with the same item, date and "
            'value as another one. Pass combine="sum" if each row is a sale '
            "of its own"
        )
    return known.reset_index(drop=True)
