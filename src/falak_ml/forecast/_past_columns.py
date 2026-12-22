# SPDX-License-Identifier: SUL-1.0
"""Finds the columns of a forecast file and reads them as numbers and dates."""

from collections import abc
import dataclasses
import re

import numpy as np
import pandas as pd

from falak_ml.forecast import _cleaning_work
from falak_ml.forecast import _column_roles
from falak_ml.forecast import _messy_text
from falak_ml.forecast import _past_subject
from falak_ml.forecast import _past_words

_THING = (
    "unique id|item|sku|product|article|material|part|store|shop|site|location"
    "|region|warehouse|branch|customer|series|id|name"
)
_WHEN = "made|created|issued"
# Checked in this order, and each column is used once.
_PATTERNS = {
    "made": (
        rf"(?:forecast )?(?:{_WHEN})(?: on| at| date)?|(?:forecast )?origin"
        r"|date made|cutoff|(?:issue|creation|run) date|as of(?: date)?"
        r"|snapshot(?: date)?"
    ),
    "available": r"(?:available|published|released)(?: at| on)?",
    "ahead": (
        r"horizon|lead|leads|lead time|h|(?:step|period|hour|day|week|month"
        r"|quarter|year)s? ahead"
    ),
    "date": (
        r"ds|date|day|week|month|quarter|period|time|timestamp|datetime"
        r"|(?:target|demand|sales|due|delivery|for) date"
        r"|(?:week|month|quarter|period|date)"
        r" (?:start|starting|end|ending|of|for|commencing|beginning|date)"
    ),
    "item": rf"(?:{_THING})(?: id| code| number| no| nr| name)?",
    "model": r"model|method|forecaster|planner|system|tool|source",
    "price": (
        r"(?:(?:unit|selling|sales|list) )?(?:price|cost)"
        r"|(?:price|cost|value) per unit|unit value"
    ),
    "actual": _past_subject.ACTUAL,
    "forecast": _past_subject.FORECAST,
}
_STARTS = {"start", "starting", "starts", "commencing", "beginning", "of"}
_SIDE = (
    r"(?:.* )?(lower|low|lo|min|upper|high|hi|max)(?: bound| limit)?"
    r"(?: (\d\d))?"
)
# Ranges of the parts of a forecast, which Prophet lists beside its own.
_TERM = (
    r"(?:trend|weekly|yearly|daily|holidays|.* terms|.* regressors.*)"
    r" (?:lower|upper)"
)
_PERCENTILE = r"(?:.* )?[pq] ?(\d\d?)"
_DOTTED = r"\s*\d{1,2}\.\d{1,2}\.\d{2,4}(?:\s.*)?"
_GROUPED = r"\s*-?[1-9]\d{0,2}(?:\.\d{3})+\s*"


@dataclasses.dataclass(frozen=True)
class Columns:
    """Names of the columns that hold each part of a forecast.

    Attributes:
        names: Column of each part found, by part. The forecast can be a list
            of columns, one for each forecaster.
        items: Columns that together name an item.
        level: Share of outcomes that the range claims to hold, if known.
    """

    names: dict[str, str | abc.Sequence[str]]
    items: tuple[str, ...]
    level: float | None = None

    def used(self) -> list[str]:
        """Lists every column that has a part."""
        return _given({**self.names, "item": self.items})


def told(found: Columns, table: str) -> str:
    """Says which column of a table was read as what."""
    parts = [
        f"{_past_words.listed(map(repr, many))} as {part}"
        for part, name in {**found.names, "item": found.items}.items()
        if (many := [name] if isinstance(name, str) else name)
    ]
    read = ", ".join(parts)
    return f"In {table}, read {read}"


def closing(name: str) -> bool | None:
    """Tells whether a date column names a period by its last day.

    Returns:
        None if the name doesn't say, as in Week.
    """
    words = set(_past_subject.plain(name).split())
    if words & {"end", "ending", "ends"}:
        return True
    return False if words & _STARTS else None


def _edge(text: str) -> tuple[str, str] | None:
    """Reads the side of a range and its number from a column name."""
    if re.fullmatch(_TERM, text):
        return None
    if match := re.fullmatch(_PERCENTILE, text):
        share = int(match[1])
        if share == 50:
            return None
        return ("lower" if share < 50 else "upper"), f"p{abs(share - 50)}"
    if match := re.fullmatch(_SIDE, text):
        side = "lower" if match[1] in ("lower", "low", "lo", "min") else "upper"
        return side, match[2] or ""
    return None


def _range(plain: dict[str, str]) -> tuple[dict[str, str], float | None]:
    """Pairs the first lower bound with the upper bound of the same level."""
    edges = {
        edge: name
        for name, text in reversed(plain.items())
        if (edge := _edge(text)) is not None
    }
    for side, mark in reversed(edges):
        if side == "lower" and ("upper", mark) in edges:
            pair = {key: edges[key, mark] for key in ("lower", "upper")}
            if not mark:
                return pair, None
            share = int(mark.lstrip("p")) / 100
            return pair, 2 * share if mark.startswith("p") else share
    return {}, None


def _match(plain: dict[str, str], taken: set[str]) -> dict[str, list[str]]:
    """Lists the unused columns whose name fits each part."""
    found: dict[str, list[str]] = {}
    for part, pattern in _PATTERNS.items():
        found[part] = [
            name
            for name, text in plain.items()
            if name not in taken and re.fullmatch(pattern, text)
        ]
        taken.update(found[part])
    _place_forecast_date(plain, found, taken)
    return found


def _place_forecast_date(plain, found, taken) -> None:
    """Reads a forecast date as the target or as the day it was made."""
    dated = [name for name in plain if plain[name] == "forecast date"]
    if dated and dated[0] not in taken:
        # Next to another date, this is the day the forecast was made.
        part = "made" if found["date"] and not found["made"] else "date"
        found[part] = found[part] or dated
        taken.add(dated[0])


def _given(chosen: abc.Mapping[str, str | abc.Sequence[str]]) -> list[str]:
    """Lists every column named by the user."""
    return [
        name
        for value in chosen.values()
        for name in ([value] if isinstance(value, str) else value)
    ]


def _check(frame: pd.DataFrame, chosen: abc.Mapping[str, object]) -> None:
    """Rejects names that are not in the table."""
    missing = [name for name in _given(chosen) if name not in frame]
    if missing:
        raise ValueError(
            f"No column {missing[0]!r}. The table has {_listed(frame)}"
        )


def _listed(frame: pd.DataFrame) -> str:
    return ", ".join(map(repr, frame.columns))


def find(
    frame: pd.DataFrame,
    chosen: abc.Mapping[str, str | abc.Sequence[str]],
    needed: abc.Sequence[str],
    pair: tuple[str, abc.Mapping[str, object]] | None = None,
) -> Columns:
    """Matches column names to the parts of a forecast.

    Args:
        frame: Table as it was read.
        chosen: Columns named by the user, which are never overruled.
        needed: Parts that must be found.
        pair: What this table is called and the columns that the user named in
            the other one, if there are two.

    Returns:
        One column for each part found.

    Raises:
        ValueError: A needed column can't be told from its name.
    """
    _check(frame, chosen)
    single = {key: name for key, name in chosen.items() if key != "item"}
    taken = set(_given(chosen))
    plain = {name: _past_subject.plain(name) for name in frame.columns}
    bounds, level = _bounds(plain, taken, single)
    taken.update(bounds.values())
    found = _match(plain, taken)
    found.update({part: _given({part: name}) for part, name in single.items()})
    parts = set(needed).difference(single)
    _past_subject.fill(frame, found, taken, parts, pair and pair[1])
    items = _given({"item": chosen.get("item", ())}) or found["item"]
    names = {part: rest[0] for part, rest in found.items() if rest}
    names = {**names, **bounds, **single}
    names.pop("item", None)
    names = {**names, **_dated(frame, found["date"], taken)}
    _require(frame, names, needed, pair)
    return Columns(names, tuple(items), level)


def _bounds(plain, taken, single) -> tuple[dict[str, str], float | None]:
    """Finds the two ends of a range unless the user named one."""
    if "lower" in single or "upper" in single:
        return {}, None
    return _range(
        {key: text for key, text in plain.items() if key not in taken}
    )


def _dated(frame: pd.DataFrame, named, taken: set[str]) -> dict[str, str]:
    """Finds the column with the dates by its name, or else by what it holds.

    Args:
        frame: Table as it was read.
        named: Columns with the name of a date. A Month from 1 to 12 beside a
            Date is none.
        taken: Columns that have a part.
    """
    names = named or [name for name in frame if name not in taken]
    # pylint: disable-next=protected-access
    dates = [name for name in names if _column_roles._is_date(frame[name])]
    if named:
        return {"date": (dates or named)[0]}
    return {"date": dates[0]} if len(dates) == 1 else {}


def _require(frame: pd.DataFrame, names, needed, pair) -> None:
    """Stops if a needed column was neither named nor found."""
    table, others = pair or ("the table", {})
    for part in needed:
        if part in names:
            continue
        advice = f"Name it with {part}="
        if part in others:
            advice = (
                f"Rename it to {others[part]!r}, since {part}= holds for both "
                "tables"
            )
        raise ValueError(
            f"Can't tell which column holds the {part} in {table}. {advice}. "
            f"It has {_listed(frame)}"
        )


def labels(frame: pd.DataFrame, names: tuple[str, ...]) -> pd.Series:
    """Names the item of every row, joining several columns with a slash."""
    if not names:
        return pd.Series("all", frame.index)
    parts = []
    for name in names:
        given = frame[name].dropna().astype(object).infer_objects()
        # pylint: disable-next=protected-access
        text = _cleaning_work._labels(given).astype(str).str.strip()
        text = text.mask(text == "", "(blank)")
        parts.append(text.reindex(frame.index, fill_value="(blank)"))
    joined = parts[0]
    for part in parts[1:]:
        joined = joined + " / " + part
    return joined


def grouped(
    frame: pd.DataFrame, found: Columns, notes: list[str]
) -> pd.DataFrame:
    """Reads 1.575 as 1575 in a table with dates such as 31.01.2025.

    Args:
        frame: Table as it was read.
        found: Its columns.
        notes: Receives a sentence about each column that this changes.
    """
    dated = frame[found.names["date"]].dropna().astype(str)
    if not dated.str.fullmatch(_DOTTED).all():
        return frame
    parts = ("forecast", "actual", "lower", "upper")
    kept = {part: found.names[part] for part in parts if part in found.names}
    for name in _given(kept):
        values = frame[name]
        if values.dtype.kind != "O":
            continue
        given = values[~_messy_text.is_blank(values)].astype(str)
        long = given[given.str.fullmatch(_GROUPED)]
        short = given.str.fullmatch(r"\s*-?\d{1,3}\s*")
        if len(long) and len(long) + short.sum() == len(given):
            read = given.str.replace(".", "").reindex(frame.index)
            frame = frame.assign(**{name: read})
            entry = long.iloc[-1]
            notes.append(
                f"Read {entry} in {name} as {read[long.index[-1]]}, since the "
                "dates are written with points too"
            )
    return frame


def numbers(frame: pd.DataFrame, name: str, notes: list[str]) -> pd.Series:
    """Reads a column of numbers, leaving blanks and stray words missing."""
    values, words, note = _messy_text.numbers(frame[name])
    notes += [note] if note else []
    if words.any():
        notes.append(f"Left out {words.sum()} words in {name}")
    return values.where(np.isfinite(values))
