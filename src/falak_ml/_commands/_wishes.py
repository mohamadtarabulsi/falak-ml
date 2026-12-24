# SPDX-License-Identifier: SUL-1.0
"""Finds the column that someone asks for in their own words."""

from collections import abc
import dataclasses
import itertools
import re

import pandas as pd

from falak_ml._commands import _guesses
from falak_ml._commands import _questions
from falak_ml._commands import _wish_reader
from falak_ml._commands import _wish_server
from falak_ml.forecast import _plain_words
from falak_ml.tables import _columns

# Words that people put around the name of a column.
_AROUND = frozenset(
    "a an and are at be by can column could do does each every estimate find "
    "for forecast from get give guess how i if in is it know many me model my "
    "next of on or our out please predict prediction predictions show tell "
    "that the their them this to train value values want was we what which "
    "who will with would you".split()
)
# In 256 questions about other public tables, the model was this sure of 179.
# Its first column was right in 90% of those, and in 45% of the rest.
_SURE = 0.9
_CHOICES = 3
# Enough rows to see that a column only counts them.
_ROWS = 2000
# A word of the wish says more about a column than its name alone.
_SHARED = 10.0
_IDENTIFIERS = {"id", "uuid", "guid", "index"}

# Wishes that no column answers, by the command that does.
_KINDS = {
    "groups": r"alike|similar|segments?|clusters?|group (?:my|the|these|them)",
    "unusual": r"unusual|odd|strange|weird|suspicious|outliers?|anomal\w+",
    "clean": r"(?:clean|repair|fix|tidy)(?: up)? (?:my|the|this|it)|messy",
    "recommend": r"recommend\w*|(?:see|buy|offer|show) next",
    "effect": r"(?:effect|impact) of|did .*(?:work|help|change|cause|matter)s?",
    "order-plan": r"(?:how much|how many|what) .*\border",
}
_COUNTS = "one two three four five six seven eight nine ten".split()
_NUMBER = "|".join([r"\d+", *_COUNTS])
_UNITS = "hour|day|week|month|quarter|year"
_AHEAD = re.compile(
    rf"\b(?:next|coming) (?:({_NUMBER}) )?({_UNITS})s?\b"
    rf"|\b(?:in|for|within) (an?|{_NUMBER}) ({_UNITS})s?\b"
    r"|\btomorrow\b"
)


@dataclasses.dataclass(frozen=True)
class Reading:
    """What a wish seems to ask for.

    Attributes:
        columns: Columns that it can mean, the likeliest first.
        sure: Whether the first one is meant beyond much doubt.
        why: What speaks for the first one.
    """

    columns: tuple[str, ...]
    sure: bool
    why: str


def _stem(word: str) -> str:
    """Makes sales and sale the same word."""
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def _words(text: str) -> list[str]:
    """Splits a wish or a name such as unitsSold into words."""
    spaced = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text).casefold()
    return [_stem(word) for word in re.findall(r"[^\W_]+", spaced)]


def _named(wish: str, names: list[str]) -> list[str]:
    """Lists the columns of which the wish is just the name."""
    timeless = _AHEAD.sub(" ", wish.casefold())
    bare = [word for word in _words(timeless) if word not in _AROUND]
    wanted = {"".join(_words(wish)), "".join(bare)} - {""}
    return [name for name in names if "".join(_words(name)) in wanted]


def _by_words(wish: str, frame: pd.DataFrame) -> list[str]:
    """Orders the columns by shared words, and then as usual answers."""
    wanted = {*_words(wish)} - _AROUND
    points = _guesses.ranked(frame)
    scores = {}
    for name in frame:
        words = {*_words(str(name))}
        shared = _SHARED * len(wanted & words)
        number = _SHARED * bool(words & _IDENTIFIERS)
        scores[name] = points.get(name, -1.0) + shared - number
    return [str(n) for n in sorted(scores, key=scores.get, reverse=True)]


def _learnable(values: pd.Series) -> bool:
    """Says whether models can learn a column, unlike row numbers or texts."""
    try:
        columns = _columns.inspect(values.head(_ROWS).to_frame(), {})
    except ValueError:
        return False
    return columns[0].role in ("number", "category")


def _choices(
    order: list[str], frame: pd.DataFrame, sure: bool
) -> tuple[str, ...]:
    """Takes the first columns that can be learned.

    Args:
        order: Names of all columns, the likeliest first.
        frame: Table with these columns.
        sure: Whether the first one stays, even if it can't be learned.
    """
    by_name = {str(name): frame[name] for name in frame}
    first = order[:1] if sure else []
    rest = (name for name in order if name not in first)
    found: abc.Iterator[str] = filter(lambda n: _learnable(by_name[n]), rest)
    names = tuple(itertools.islice(itertools.chain(first, found), _CHOICES))
    return names or tuple(order[:1])


def _by_server(wish: str, file: str, frame: pd.DataFrame) -> Reading:
    """Lets a larger model that the user runs read the wish."""
    columns = _wish_reader.samples(frame)
    order, sure = _wish_server.order(wish, file, columns)
    why = "your model picked it twice" if sure else "your model wavered"
    return Reading(_choices(order, frame, sure), sure, why)


def _by_model(wish: str, file: str, frame: pd.DataFrame) -> Reading:
    """Lets the language model read the wish."""
    columns = _wish_reader.samples(frame)
    *chances, none = _wish_reader.chances(wish, file, columns)
    scores = {name: chance for (name, _), chance in zip(columns, chances)}
    order = sorted(scores, key=scores.__getitem__, reverse=True)
    sure = scores[order[0]] > _SURE
    names = _choices(order, frame, sure)
    best = scores[names[0]]
    if none > best:
        return Reading(names, False, "no column seems to hold it")
    # No model is ever certain.
    share = _plain_words.percent(min(best, 0.99))
    return Reading(names, sure, f"your words fit it, {share} sure")


def read(wish: str, file: str, frame: pd.DataFrame) -> Reading:
    """Finds the columns that a wish can mean.

    A name goes before everything else. Then the small language model reads
    the wish, if it is installed. Without it, shared words and usual names
    decide, which is never sure.

    Args:
        wish: What someone wants to know, such as "who will leave?".
        file: Name of the file.
        frame: Table with numbers and dates read from text.
    """
    names = [str(name) for name in frame]
    if len(exact := _named(wish, names)) == 1:
        return Reading((exact[0],), True, "you named it")
    try:
        if _wish_server.address():
            return _by_server(wish, file, frame)
        if _wish_reader.installed():
            return _by_model(wish, file, frame)
    except OSError as error:
        print(f"Only names count, as the language model is missing: {error}")
    likely = _choices(_by_words(wish, frame), frame, False)
    return Reading(likely, False, "its name fits your words best")


def _asks(wish: str, kind: str, names: list[str]) -> bool:
    """Says whether a wish asks for a command, and not for a column."""
    found = re.search(rf"\b(?:{_KINDS[kind]})\b", wish.casefold())
    # Someone with a column called segment may want to predict it.
    word = found and _stem(found.group().split()[0])
    return bool(word) and not any(word in "".join(_words(n)) for n in names)


def other(wish: str, found: _questions.Overview, ask: bool) -> int:
    """Finds the question that a wish asks for if it isn't about a column.

    Args:
        wish: What someone wants to know.
        found: Questions that the file can answer.
        ask: Whether someone is there to fill in what a question leaves open.

    Returns:
        The place of the question, from 1, or 0.
    """
    names = [str(name) for name in found.table]
    if len(_named(wish, names)) == 1:
        return 0
    kinds = [kind for kind in _KINDS if _asks(wish, kind, names)]
    places = (
        number
        for number, question in enumerate(found.questions, 1)
        if question.command[0] in kinds and (ask or question.ready)
    )
    return next(places, 0)


def periods(wish: str, freq: str) -> int:
    """Counts how many periods ahead a wish such as "next month" looks.

    Args:
        wish: What someone wants to know.
        freq: Time from one row to the next.

    Returns:
        The number of periods, or 0 if the wish doesn't say.
    """
    if not (found := _AHEAD.search(wish.casefold())):
        return 0
    text, unit = found[1] or found[3], found[2] or found[4] or "day"
    count = 1
    if text in _COUNTS:
        count = _COUNTS.index(text) + 1
    elif text and text.isdecimal():
        count = int(text)
    if unit == "quarter":
        count, unit = 3 * count, "month"
    start = pd.Timestamp(2026, 1, 1)
    end = start + pd.DateOffset(**{f"{unit}s": count})
    dates = pd.date_range(start, end, freq=freq, inclusive="right")
    return max(1, len(dates))


def command(
    wish: str, columns: tuple[str, ...], file: str, found: _questions.Overview
) -> list[str]:
    """Returns the command that predicts the columns.

    Rows that follow each other in time get a forecast, if the column holds
    numbers. All other tables get a model that learns from the other columns.

    Args:
        wish: What someone wants to know.
        columns: Columns that hold it, the likeliest first.
        file: Path of the table.
        found: What the table holds.
    """
    by_name = {str(name): found.table[name] for name in found.table}
    kinds = ["explore", "table"]
    if pd.api.types.is_numeric_dtype(by_name[columns[0]]):
        kinds.append("auto")
    options = (q for q in found.questions if q.command[0] in kinds)
    question = next(options, None)
    if question and question.command[0] == "auto":
        ahead = periods(wish, found.periods["freq"])
        ahead = str(ahead or question.command[-1].default)
        return ["auto", file, "--target", columns[0], "--horizon", ahead]
    date = found.periods.get("date")
    dated = isinstance(date, str) and date not in columns
    time = ["--time", date] if dated else []
    return ["explore", file, *time, "--columns", *columns]
