# SPDX-License-Identifier: SUL-1.0
"""Leaves out actual values that are not known yet or stand for none."""

import numpy as np
import pandas as pd

from falak_ml.forecast import _calendar_guess
from falak_ml.forecast import _fault_rules as rules
from falak_ml.forecast import _past_calendar
from falak_ml.forecast._past_words import plural


def blank_codes(known: pd.DataFrame, notes: list[str]) -> pd.DataFrame:
    """Empties values such as -999 that stand for a missing one.

    Args:
        known: Outcomes with item, ds and actual.
        notes: Receives a sentence if there are such values.
    """
    rows = known[["item", "ds", "actual"]].reset_index(drop=True).dropna()
    # Among single sales, 999 can be the price of a large one.
    if rows.drop_duplicates().duplicated(["item", "ds"]).any():
        return known
    rows = rows.sort_values(["item", "ds"], kind="stable")
    codes = pd.factorize(rows["item"])[0]
    values = rows["actual"].to_numpy(dtype=float)
    groups = rules.Groups(codes)
    odd = rules.missing_codes(values, groups, np.zeros(len(values)))
    if not odd.any():
        return known
    count = plural(int(odd.sum()), "actual value")
    notes.append(
        f"Left out {count} such as {values[odd][-1]:g}, which stands for a "
        "missing value"
    )
    actual = known["actual"].to_numpy(dtype=float, copy=True)
    actual[rows.index[odd]] = np.nan
    return known.assign(actual=actual)


def drop_cut_days(known: pd.DataFrame, notes: list[str]) -> pd.DataFrame:
    """Leaves out a first or last day of which a file holds only some hours.

    Args:
        known: Outcomes with ds.
        notes: Receives a sentence about each such day.
    """
    days = known["ds"].dt.normalize()
    if known.empty or days.eq(known["ds"]).all():
        return known
    first, last = _calendar_guess.partial(known["ds"], days, "D")
    for cut, day, word, moment in (
        (first, days.min(), "start", known["ds"].min()),
        (last, days.max(), "end", known["ds"].max()),
    ):
        if cut:
            known = known[days.loc[known.index] != day]
            notes.append(
                f"Left out the actuals of {day:%Y-%m-%d}, since they {word} at "
                f"{moment:%H:%M}"
            )
    return known


def drop_running(
    known: pd.DataFrame, calendar: _past_calendar.Calendar, notes: list[str]
) -> pd.DataFrame:
    """Leaves out outcomes of a period that is not over yet.

    Args:
        known: Outcomes with ds, which is the date of a period.
        calendar: All periods.
        notes: Receives a sentence if there are such outcomes.
    """
    place = calendar.ends.searchsorted(pd.Timestamp.now())
    if "available" in known or not 0 < place < len(calendar.ends):
        return known
    date = calendar.dates[place]
    if known["ds"].max() != date:
        return known
    running = known["ds"] == date
    text = f"{calendar.unit} {date:%Y-%m-%d}, which is not over yet"
    if running.all():
        raise ValueError(
            f"The only actuals are of the {text}. Pass a table with values of "
            "the past"
        )
    notes.append(f"Left out the actuals of the {text}")
    return known[~running]
