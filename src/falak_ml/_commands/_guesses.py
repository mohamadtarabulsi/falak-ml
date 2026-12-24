# SPDX-License-Identifier: SUL-1.0
"""Guesses from names and values what each column of a table is for."""

import collections
from collections import abc

import numpy as np
import pandas as pd

from falak_ml.forecast import _auto_plan
from falak_ml.forecast import _column_roles
from falak_ml.forecast import _messy_text
from falak_ml.tables import _columns
from falak_ml.tables import _media_cells

_WORDS = {
    "answer": (
        "target label y class outcome churn churned attrition left exited "
        "cancelled canceled default defaulted repaid approved survived fraud "
        "fraudulent sold selling sale returned response converted conversion "
        "recommended subscribed readmitted failure failed event risk stroke "
        "disease diagnosis satisfaction satisfied quality rating grade score "
        "species price rent salary income charges value strength yield delay "
        "duration trip mpg reported status result late state"
    ),
    "treated": (
        "treated treatment treat discount campaign coupon promo promotion "
        "offer variant arm exposed emailed mailed voucher program pilot "
        "intervention experiment group version email saw received attended"
    ),
    "result": (
        "sales revenue spend spent amount orders converted conversion "
        "purchased bought purchases profit outcome result final score visits "
        "visit growth followup after post signups installs downloads y value "
        "output retained retention"
    ),
    "time": (
        "duration survival lifetime time futime survtime ostime rfstime "
        "cycles tenure months weeks days hours years month week age"
    ),
    "event": (
        "event left churn churned attrition exited cancelled canceled failed "
        "failure fail died death dead relapse relapsed arrest happened broke "
        "broken stopped quit prepaid claimed censored fustat fstat status"
    ),
    "channel": (
        "tv radio search social display facebook meta google instagram tiktok "
        "youtube email print ooh billboard billboards ads newspaper podcast "
        "affiliate linkedin influencer digital video"
    ),
    "actual": "actual actuals outcome observed real sales sold demand y",
}
# Words that a column can share with a role that it doesn't have.
_OTHERS = {
    "result": "prior pre before baseline previous last total competitor cost",
    "time": "lead spent response arrival departure trip avg average",
    "event": "marital employment",
    "channel": "sales revenue orders total competitor",
}
# Words that say little unless the column is the last one or has two answers.
_SOFT = {"answer": {"income", "state"}, "time": {"age"}}
_MONEY = {"spend", "spent", "cost", "costs", "budget", "investment", "mdsp"}
_PAIRED = ("treated", "event")
# In 70 public tables, the right column is among the first three in 50.
_GUESSES = 3
# More kinds of text than this are names, not answers.
_MOST_KINDS = 30


def _numeric(values: pd.Series) -> bool:
    """Says whether a column holds amounts instead of two answers."""
    return pd.api.types.is_numeric_dtype(values) and values.nunique() > 2


def _two(values: pd.Series) -> bool:
    """Says whether a column holds two answers, such as yes and no."""
    if _media_cells.holds_objects(values):
        return False
    kinds = values.dropna().drop_duplicates().astype(str).str.strip()
    return kinds[kinds.ne("")].nunique() == 2


def _fits(values: pd.Series, role: str) -> bool:
    """Says whether the values can serve a role."""
    if role == "answer":
        if pd.api.types.is_datetime64_any_dtype(values):
            return False
        numbers = pd.api.types.is_numeric_dtype(values)
        return numbers or values.nunique() <= _MOST_KINDS
    # What was done and what happened are yes or no. The rest are amounts.
    if role in _PAIRED:
        return _two(values)
    return _numeric(values) or (role == "result" and _two(values))


def strength(name: str, role: str) -> int:
    """Returns how much a name says about a role.

    Returns:
        3 if it is a known word, 2 if it starts or ends with one, 1 if it has
        one, and 0 if it has none or a word that rules the role out.
    """
    known = _WORDS[role].split()
    words = _column_roles.words(name)
    if {*words} & {*_OTHERS.get(role, "").split()}:
        return 0
    if {*words} & {*known} <= _SOFT.get(role, set()):
        return int(any(word in known for word in words))
    if len(words) == 1 and words[0] in known:
        return 3
    if words and (words[0] in known or words[-1] in known):
        return 2
    return int(any(word in known for word in words))


def why(frame: pd.DataFrame, name: str, role: str) -> str:
    """Explains what speaks for a column in a role."""
    if name not in frame:
        return ""
    reasons = {
        3: ["its name is a usual one"],
        2: ["its name begins or ends with a usual word"],
        1: ["its name holds a usual word"],
    }.get(strength(name, role), [])
    if role in ("answer", *_PAIRED) and _two(frame[name]):
        reasons.append("it has two values")
    if role in ("answer", "result") and name == frame.columns[-1]:
        reasons.append("it is the last column")
    return ", ".join(reasons) or "its values fit"


def timed(name: str) -> bool:
    """Says whether a column was kept to learn when something happens."""
    known, level = _WORDS["time"].split(), strength(name, "time")
    asked = {*known[: known.index("tenure")]} & {*_column_roles.words(name)}
    return level > 2 or (level > 1 and bool(asked))


def named(frame: pd.DataFrame, role: str) -> list[str]:
    """Lists the columns whose name and values fit a role, best name first.

    Args:
        frame: Table with one row per date, customer or order.
        role: answer, treated, result, time, event, channel or actual.

    Returns:
        Names of columns, possibly none.
    """
    order = _WORDS[role].split()
    found = {}
    for name in frame:
        level = strength(str(name), role)
        if level and _fits(frame[name], role):
            words = _column_roles.words(str(name))
            rank = min(order.index(word) for word in words if word in order)
            found[name] = (-level, rank)
    return sorted(found, key=found.__getitem__)


def first(frame: pd.DataFrame, role: str, but: abc.Container = ()) -> str:
    """Returns the best column for a role, or an empty text."""
    return next((n for n in named(frame, role) if n not in but), "")


def _paid(frame: pd.DataFrame) -> dict[str, list[str]]:
    """Returns the words of each column that can hold money spent."""
    never = {*_OTHERS["channel"].split()}
    words = {
        name: _column_roles.words(str(name))
        for name in frame
        if _numeric(frame[name])
    }
    return {
        name: found for name, found in words.items() if not never & {*found}
    }


def _alike(words: dict[str, list[str]], known: list[str]) -> list[str]:
    """Adds the columns that end with a word that two known ones share."""
    ends = collections.Counter(words[name][-1] for name in known)
    # A name of one word shares no ending.
    longer = [name for name, found in words.items() if len(found) > 1]
    added = {name for name in longer if ends[words[name][-1]] > 1}
    return [name for name in words if name in added.union(known)]


def channels(frame: pd.DataFrame) -> list[str]:
    """Lists the columns with money spent on advertising.

    Two columns such as tv_spend and radio_spend are enough. A word that two
    known channels share, as in tv_S and search_S, adds the others with it.
    """
    words = _paid(frame)
    paid = [name for name, found in words.items() if _MONEY & {*found}]
    if len(paid) > 1:
        return paid
    known = named(frame, "channel")
    return _alike(words, [name for name in known if name in words])


def _points(frame: pd.DataFrame, name: str) -> float:
    """Scores a column as the answer by its name, place and values."""
    words = _column_roles.words(str(name))
    level = strength(str(name), "answer")
    if "y" in words and "x" in frame:
        return 0
    known = sum(word in _WORDS["answer"].split() for word in words)
    asked = words[:1] in (["is"], ["was"], ["did"]) and level > 0
    # Tables for machine learning usually end with the answer.
    last = 1.5 * (name == frame.columns[-1])
    return 2 * level + _two(frame[name]) + last + asked + 0.5 * (known > 1)


def ranked(frame: pd.DataFrame) -> dict[str, float]:
    """Scores the columns that can be an answer, best first."""
    names = [name for name in frame if _fits(frame[name], "answer")]
    # The later of two equal columns wins.
    points = {name: _points(frame, name) for name in names[::-1]}
    order = sorted(points, key=points.__getitem__, reverse=True)
    return {name: points[name] for name in order}


def guesses(frame: pd.DataFrame, but: abc.Container = ()) -> tuple[str, ...]:
    """Lists the best guesses at the column to predict, best first."""
    names = [str(name) for name in ranked(frame) if name not in but]
    return tuple(names[:_GUESSES])


def answer(frame: pd.DataFrame) -> tuple[str, bool]:
    """Guesses which column people want to predict.

    Returns:
        The column, or an empty text, and whether its name or its two values
        support the guess. The place in the table alone doesn't.
    """
    best, points = next(iter(ranked(frame).items()), ("", 0))
    if not points:
        return "", False
    # A place or a pair of values alone would score less.
    return str(best), points >= 2.5


def models(frame: pd.DataFrame) -> tuple[str, str] | None:
    """Finds the forecasts of two models beside the outcome.

    Returns:
        The model in use and the new one, or None. A column called new is the
        new one, or else the later column.
    """
    if not (actual := first(frame, "actual")):
        return None
    numbers = [n for n in frame if n != actual and _numeric(frame[n])]
    if len(numbers) != 2:
        return None
    numbers.sort(key=lambda name: "new" in _column_roles.words(str(name)))
    actuals = frame[actual]
    # Forecasts move with the outcome. Prices and visitors have other sizes.
    near = [
        (frame[name] - actuals).abs().median() < 0.5 * actuals.abs().median()
        for name in numbers
    ]
    return (numbers[0], numbers[1]) if all(near) else None


def _regular(
    frame: pd.DataFrame, typed: pd.DataFrame
) -> tuple[_auto_plan.Plan, pd.DataFrame | None]:
    """Reads the table as periods, or returns no rows if it has none."""
    likely = _column_roles.likely(typed)
    for fixed in ({}, *({"target": name} for name in likely[:1])):
        plan = _auto_plan.Plan(fixed=fixed)
        try:
            rows = _auto_plan.rows(plan, frame)[0].data
        except ValueError:
            continue
        # The user chose nothing yet.
        plan.reasons |= dict.fromkeys(fixed, "its name and values fit best")
        return plan, rows
    return plan, None


def _by_date(frame: pd.DataFrame) -> bool:
    """Whether a table has one row per date and series."""
    frame = frame.reset_index(drop=True)
    plan, rows = _regular(frame, _columns.convert(frame))
    # Rows that share a date are cases, and those need no date.
    return rows is not None and plan.values["combine"] is None


def _check_dates(frame: pd.DataFrame) -> None:
    """Raises an error if a few cells hide that a table goes by date."""
    for name in frame.select_dtypes(exclude="number"):
        odd = _messy_text.undated(frame[name])
        filled = (~_messy_text.is_blank(frame[name])).sum()
        if not 0 < len(odd) < filled / 2:
            continue
        rest = frame.drop(index=odd.index)
        # If the way to write dates changes, only a part of them is regular.
        blocks = frame.index.isin(odd.index).cumsum()[rest.index]
        longest = rest[blocks == np.bincount(blocks).argmax()]
        if _by_date(rest) or _by_date(longest):
            raise ValueError(_messy_text.no_date(odd))


def periods(
    frame: pd.DataFrame, typed: pd.DataFrame
) -> tuple[_auto_plan.Plan, pd.DataFrame | None]:
    """Reads the table as periods, with a guess if the target is unclear.

    Args:
        frame: Table as it was read.
        typed: The same table with numbers and dates read from text.

    Returns:
        The choices, and the rows or None if the table has no periods.

    Raises:
        ValueError: If only a few cells, such as a total, have no date.
    """
    plan, rows = _regular(frame, typed)
    if rows is None:
        _check_dates(frame)
    return plan, rows
