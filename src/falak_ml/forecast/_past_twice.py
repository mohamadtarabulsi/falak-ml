# SPDX-License-Identifier: SUL-1.0
"""Finds outcomes that a table holds several times."""

import re

import numpy as np
import pandas as pd

from falak_ml.forecast import _past_columns

_TOTAL = "(?:grand )?totals?|all|sum|overall|gesamt"
# Share of the dates on which a label has to be the total of the others.
_MOST = 0.9
# Dates that show it if the label has another name.
_SHOWN = 5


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
        if share >= _MOST and re.fullmatch(_TOTAL, str(label).strip().lower()):
            return label
    # Two equal labels can't show which one is the total.
    equal = values[values["others"] > 1].groupby(name)["equal"]
    sure = equal.mean()[(equal.mean() >= _MOST) & (equal.size() >= _SHOWN)]
    return None if sure.empty else sure.index[0]


def without_parts(
    known: pd.DataFrame, split: pd.DataFrame, notes: list[str]
) -> pd.DataFrame:
    """Keeps only the total where a table has it beside its parts.

    Args:
        known: Outcomes with item, ds and actual.
        split: Columns that name the parts, such as the products of a store,
            for the same rows.
        notes: Receives a sentence about each total.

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
            f"Used only the actuals whose {name} is {label}, since they are "
            "the sum of the others"
        )
    return known.loc[rows.index]
