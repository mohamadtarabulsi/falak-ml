# SPDX-License-Identifier: SUL-1.0
"""Finds the forecast and the outcome that are about the same quantity."""

from collections import abc
import re

import pandas as pd

from falak_ml.forecast import _messy_text

_SIZE = "value|values|qty|quantity|units|sales|demand|volume|amount|orders"
_GUESS = (
    "forecast|forecasts|fcst|prediction|predictions|predicted|pred|yhat|y hat"
    "|projection|projected|plan|planned|expected|estimate|estimated|budget"
    "|p50|q50|median|consensus"
)
_TRUTH = "actual|actuals|observed|realized|realised|real|outcome|y true"
ACTUAL = rf"y|(?:{_TRUTH})(?: (?:{_SIZE}))?|(?:{_SIZE}) (?:{_TRUTH})"
FORECAST = rf"(?:{_GUESS})(?: (?:{_SIZE}))?|(?:{_SIZE}) (?:{_GUESS})"
_LOOSE_ACTUAL = rf"(?:{_SIZE})(?: sold)?|sold|revenue"


def plain(name: object) -> str:
    """Writes ForecastQty and forecast_qty as forecast qty."""
    text = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(name))
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def is_forecast(name: object) -> bool:
    """Says whether a name has a word such as forecast or planned."""
    return _has(_GUESS, name)


def _about(name: object) -> set[str]:
    """Returns the words that say what is forecast, such as price."""
    rest = re.sub(rf"\b(?:{_GUESS}|{_TRUTH})\b", " ", plain(name))
    return {word.rstrip("s") for word in rest.split()}


def _has(words: str, name: str) -> bool:
    return bool(re.search(rf"\b(?:{words})\b", plain(name)))


def _partners(
    names: abc.Iterable[str],
    usual: abc.Sequence[str],
    other: object,
    part: str,
) -> list[str]:
    """Lists the columns that can be compared with the other half of a pair.

    Args:
        names: Columns with numbers that have no part yet.
        usual: Columns with a usual name of the wanted part, such as Actual.
        other: Name of the forecast or the outcome, or None if it is unknown.
        part: The wanted part, which is forecast or actual.

    Returns:
        The columns, best first. Price comes before Actual units for Forecast
        price, and Actual comes before Sales for Sales forecast.
    """
    about = _about(other) if isinstance(other, str) else set()
    own = _GUESS if part == "forecast" else _TRUTH

    def rank(name):
        same = bool(about) and _about(name) == about
        if same and _has(own, name):
            return 0
        if name in usual and not _about(name):
            return 1
        return 2 if same else 3

    same = [
        name
        for name in names
        if name != other
        and rank(name) < 3
        and _has(_GUESS, name) == (part == "forecast")
    ]
    return sorted([*usual, *same], key=rank)


def _numeric(frame: pd.DataFrame, names: abc.Iterable[str]) -> list[str]:
    """Keeps the columns that hold numbers, also when stored as text."""
    return [
        name
        for name in names
        if pd.api.types.is_numeric_dtype(frame[name])
        or _messy_text.looks_numeric(frame[name])
    ]


def _rest(rest, part, known) -> list[str]:
    """Returns the only number column left for a value with no known name."""
    loose = [name for name in rest if re.fullmatch(_LOOSE_ACTUAL, plain(name))]
    if part == "actual":
        rest = loose[:1] or rest
    elif not known:
        # Sales beside an unknown name are more likely the outcome.
        rest = [name for name in rest if name not in loose]
    return rest if len(rest) == 1 else []


def _alone(free: list[str], part: str) -> list[str]:
    """Returns the one name with a word such as predicted, or actual."""
    own = _GUESS if part == "forecast" else _TRUTH
    named = [name for name in free if _has(own, name)]
    return named if len(named) == 1 else []


def _find(free, found, part, pair) -> list[str]:
    """Lists the columns that fit a part, best first."""
    other = "actual" if part == "forecast" else "forecast"
    known = found[other] if pair is None else [pair.get(other), *found[other]]
    mate = next(filter(None, known), None)
    names = _partners(free + found["price"], found[part], mate, part)
    names = names or _alone(free, part) or _rest(free, part, known)
    if not names and pair is not None and part == "actual":
        # The outcomes have no other number, so the price is what is forecast.
        names = found["price"]
    return names


def fill(
    frame: pd.DataFrame,
    found: dict[str, list[str]],
    taken: set[str],
    needed: abc.Collection[str],
    pair: abc.Mapping[str, object] | None,
) -> None:
    """Finds the columns with the forecast and the outcome.

    Args:
        frame: Table as it was read.
        found: Columns of each part, which this changes.
        taken: Columns that have a part, which this changes.
        needed: Parts to find. Only forecast and actual count here.
        pair: Known columns of the other table, or None if there is just one.
    """
    for part in ("forecast", "actual"):
        if part not in needed:
            continue
        free = _numeric(frame, [name for name in frame if name not in taken])
        if names := _find(free, found, part, pair):
            found[part] = names
            taken.update(names)
            rest = [name for name in found["price"] if name not in names]
            found["price"] = rest
