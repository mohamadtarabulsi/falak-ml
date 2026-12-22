# SPDX-License-Identifier: SUL-1.0
"""Read the words of input columns, which people spell in several ways."""

import pandas as pd

from falak_ml.forecast import _blank_marks as marks
from falak_ml.forecast import _messy_text as text
from falak_ml.forecast import _plain_words as plain
from falak_ml.forecast.settings import Settings


def said(values: pd.Series) -> pd.Series:
    """Writes entries as words without spare spaces, and blanks as no text."""
    written = text.whole(values).astype(str).mask(values.isna(), "")
    bare = {entry: " ".join(entry.split()) for entry in written.unique()}
    return written.map(bare)


def alike(values: pd.Series) -> pd.Series:
    """Gives words that differ only in case or spaces their usual spelling."""
    if values.dtype.kind != "O":
        return values
    words = said(values)
    counts = words[words.ne("")].value_counts()
    # The spelling that most rows have comes last and wins.
    order = sorted(counts.index, key=lambda word: (counts[word], word))
    usual = {word.casefold(): word for word in order}
    return words.map(
        {word: usual.get(word.casefold()) for word in words.unique()}
    )


def _apart(listed: list[str]) -> bool:
    """Tells whether the settings list two spellings of a word."""
    return len({word.casefold() for word in listed}) < len(listed)


def read(values: pd.Series, listed: list[str]) -> pd.Series:
    """Writes entries as words, spelled as in the settings.

    Settings that list two spellings of a word keep them apart.

    Args:
        values: Column with text.
        listed: Words of this column that are inputs.
    """
    words = said(values)
    if _apart(listed):
        return words
    known = {" ".join(word.split()).casefold(): word for word in listed}
    return words.map(
        {word: known.get(word.casefold(), word) for word in words.unique()}
    )


def columns(data: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Replaces text columns by 0 and 1 columns, and spells labels one way.

    A blank stays blank, unless an empty word is listed.
    """
    added = {}
    for name in settings.categorical:
        added[name] = alike(data[name])
    for name, listed in settings.flags.items():
        words = read(data[name], listed)
        for word in listed:
            column = words.eq(word).astype(float)
            if "" not in listed:
                column = column.mask(words.eq(""))
            added[f"{name}={word}"] = column
    return data.drop(columns=list(settings.flags)).assign(**added)


def merged(data: pd.DataFrame, settings: Settings) -> list[str]:
    """Says which spellings in the columns in use count as one word."""
    notes = []
    for name in (*settings.flags, *settings.categorical):
        if _apart(settings.flags.get(name, [])):
            continue
        groups = {}
        for word in sorted(said(data[name]).unique()):
            groups.setdefault(word.casefold(), []).append(word)
        same = [" / ".join(group) for group in groups.values() if group[1:]]
        if same:
            notes.append(
                f"{name} holds {plain.listed(same)}. Words that differ only "
                "in capitals count as one"
            )
    return notes


def _others(values: pd.Series, listed: list[str]) -> list[str]:
    """Lists the words that are no inputs, starting with the most common."""
    words = read(alike(values), listed).value_counts().index
    known = {"", *map(str.casefold, listed)}
    return [word for word in words if word.casefold() not in known]


def _meaning(others: list[str], listed: list[str]) -> str:
    """Says what a word counts as that is no input."""
    # Two words share a single input, which is 0 for the other one.
    if "" not in listed and others:
        return others[0]
    if "" in listed or len(listed) == 1:
        return "no"
    return f"none of {plain.listed(listed, len(listed))}"


def _line(name: str, words: list[str], meaning: str, seen: bool) -> list[str]:
    """Says that some words of a column are not known, if there are any."""
    if not words:
        return []
    verb = "it counts" if len(words) == 1 else "they count"
    where = " in the dates to forecast and never before"
    advice = (
        "Check the spelling, as the forecast knows nothing about a new word"
    )
    if seen:
        where = ", which the settings do not list"
        advice = "Start again with an automatic forecast to learn from it"
    return [
        f"{name} holds {plain.listed(words)}{where}, so {verb} as {meaning}. "
        f"{advice}"
    ]


def _strange(past: pd.Series, plan: pd.Series, listed: list[str]) -> list[str]:
    """Names the words of one column that need an input and have none."""
    seen = _others(past, listed)
    meaning = _meaning(seen, listed)
    same = {meaning.casefold()}
    same = marks.NO if same <= marks.NO else same
    seen = [word for word in seen if word.casefold() not in same]
    same = {*same, *map(str.casefold, seen)}
    new = [w for w in _others(plan, listed) if w.casefold() not in same]
    return [
        *_line(past.name, new, meaning, False),
        *_line(past.name, seen, meaning, True),
    ]


def strange(
    data: pd.DataFrame, settings: Settings, last, wanted: pd.DataFrame
) -> list[str]:
    """Names the words that the inputs in use do not know.

    Args:
        data: Cleaned rows with their text columns.
        settings: Settings with the words that are inputs.
        last: Last date with a target.
        wanted: Pairs of a series and a date to forecast.
    """
    past, lines = data[data["ds"] <= last], []
    plan = wanted.merge(data[["unique_id", "ds", *settings.flags]])
    for name, listed in settings.flags.items():
        used = any(f"{name}={word}" in settings.known for word in listed)
        ahead = plan[name] if used else plan[name][:0]
        lines += _strange(past[name], ahead, listed)
    return lines
