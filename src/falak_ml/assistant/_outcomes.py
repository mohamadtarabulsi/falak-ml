# SPDX-License-Identifier: SUL-1.0
"""Reads the column to predict the way people fill it in."""

import numpy as np
import pandas as pd

from falak_ml.assistant import _words
from falak_ml.forecast import _messy_text
from falak_ml.tables import _columns
from falak_ml.tables import _media_cells
from falak_ml.tables import _written

# The word "none" can be an answer, such as a product without a defect.
# pylint: disable-next=protected-access
_OPEN = {*_messy_text._BLANK, *"–—", "#n/a", "n.a."} - {"none"}
# Words that say as little as a blank among numbers. Alone they can be answers.
_LATER = _columns.UNKNOWN | {"open"}
_FEWEST = 20
# Different numbers from which a few words are no answers beside them.
_MANY = 10
_YES = {"yes", "y", "true"}
_NO = {"no", "n", "false"}
# Share of equal rows that is more than a slip.
_COPIES = 0.05
# Share of different values that a column with an amount or a name has.
_VARIED = 0.9


def _text(answers: pd.Series) -> pd.Series:
    """Writes answers as text, which is empty in blank cells."""
    return answers.astype(str).str.strip().mask(answers.isna(), "")


def _amounts(names: pd.Series) -> pd.Series | None:
    """Reads answers of which most are many different numbers.

    Returns:
        Numbers, missing for other text and for codes such as 07030, or
        nothing if the answers are words.
    """
    plain = _written.without(names, _written.unit(names))
    found = _columns.read_numbers(plain).mask(names.str.match(r"0\d"))
    many = found.nunique() > _MANY and found.notna().mean() > 0.5
    return found if many else None


def waits(answers: pd.Series) -> pd.Series:
    """Finds rows without an answer, also those with a mark such as ?."""
    text = _text(answers)
    # Beside +, as in the result of a blood test, - is an answer.
    marks = _OPEN.difference("-–—") if text.eq("+").any() else _OPEN
    blank = text.str.lower().isin(marks)
    if _amounts(text[~blank]) is not None:
        blank |= text.str.lower().isin(_LATER)
    return blank


def _single(known: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Keeps one of several equal rows, as an export can repeat them.

    A model would be tested on copies of its training rows, and seem to know
    the answers. But rows with a few short answers can be equal by chance. So
    one column has to differ in nearly all of the rows that are left, and
    these must not be as few as the brands in a list of sales.
    """
    if any(_media_cells.holds_objects(known[name]) for name in known):
        # Lists of files or whole photos can't be compared like this.
        return known, []
    copies = known.duplicated()
    rows = known[~copies]
    varied = rows.nunique().max() >= _VARIED * len(rows)
    few = len(rows) < min(100, len(known) / 5)
    if copies.mean() <= _COPIES or few or not varied:
        return known, []
    return rows, [
        f"{copies.sum():,} of {len(known):,} rows with an answer are exact "
        "copies of others. The models learned from one row of each"
    ]


def apart(
    frame: pd.DataFrame, target: str
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Separates rows with an answer from rows that wait for one.

    Returns:
        Both kinds of rows, and notes on what was left out, such as marks for
        no answer.
    """
    blank = waits(frame[target])
    known, notes = _single(frame[~blank])
    if len(known) < _FEWEST:
        raise ValueError(
            f"Only {len(known)} different rows have a value in {target!r}. At "
            f"least {_FEWEST} are needed to learn from"
        )
    text = _text(frame[target])
    marked = text[blank & text.ne("")]
    if len(marked):
        used = " or ".join(marked.unique())
        notes.append(
            f"In {len(marked):,} of {len(frame):,} rows, {target} is {used}, "
            "which counts as no answer. If it is an answer, replace it by "
            "another word"
        )
    waiting = frame[blank].drop(columns=target).reset_index(drop=True)
    return known.reset_index(drop=True), waiting, notes


def spelled(names: pd.Series) -> tuple[pd.Series, str | None]:
    """Gives answers such as yes and YES the spelling that most rows have.

    Y and TRUE also count as yes, but only if no answer says anything else.

    Returns:
        The answers, and a note if any was changed.
    """
    keys = names.str.casefold().str.split().str.join(" ")
    if keys.isin(_YES | _NO).all():
        keys = keys.isin(_YES).map({True: "yes", False: "no"})
    usual = names.groupby(keys).agg(lambda group: group.mode().iat[0])
    found = keys.map(usual).rename(names.name)
    odd = names[found.ne(names)]
    if odd.empty:
        return names, None
    merged = []
    for label, group in odd.groupby(found):
        words = sorted(group.unique())
        listed = " and ".join(words)
        verb = "count" if len(words) > 1 else "counts"
        merged.append(f"{listed} {verb} as {label}")
    said = ", ".join(merged[:3]) + (", and so on" if merged[3:] else "")
    return found, (
        f"{names.name} has different spellings of the same answer. {said}"
    )


def _check_words(names: pd.Series) -> None:
    """Stops if text that is to be learned as words holds numbers or dates."""
    amounts = _amounts(names)
    if amounts is not None and amounts.isna().any():
        odd = names[amounts.isna()]
        raise ValueError(
            f"{names.name} holds numbers, but also text such as "
            f"{_words.plain(odd.iloc[0])!r} in {len(odd):,} of {len(names):,} "
            "rows. Ask the user to correct such cells, or to clear them if "
            "they mean no answer. If the numbers are codes, put a letter in "
            "front of each"
        )
    dates = names[~names.str.fullmatch(r"\d+") & ~_messy_text.is_blank(names)]
    if len(dates) > len(names) / 2 and _messy_text.undated(dates).empty:
        raise ValueError(
            f"{names.name} holds dates, which can't be predicted. Add a "
            "column with the number of days from an earlier date to this one, "
            "and predict that column"
        )


def _named(names: pd.Series) -> tuple[pd.Series, list[str]]:
    """Keeps answers as text, which must repeat to be learned from."""
    _check_words(names)
    names, note = spelled(names)
    counts = names.value_counts()
    if counts.iat[-1] < 2:
        raise ValueError(
            "Answers must be numbers, or words that are in at least two rows "
            f"each. {names.name} holds words and "
            f"{_words.plain(counts.index[-1])!r} in one row only. Ask the "
            "user to correct or clear such cells"
        )
    # Categories stay words, also where some of them are digits.
    return names.astype("category"), [note] if note else []


def _numbers(names: pd.Series, unit: str) -> tuple[pd.Series, list[str]]:
    """Reads answers such as $1,250 or 45 min, unless some are no numbers.

    Returns:
        Numbers, all missing if some answers are words, and notes.
    """
    plain = _written.without(names, unit)
    if not _messy_text.looks_numeric(plain):
        return pd.Series(np.nan, names.index, name=names.name), []
    amounts, _, note = _messy_text.numbers(plain)
    notes = [note] if note else []
    if unit:
        notes.append(f"The predictions of {names.name} are in {unit}")
    return amounts, notes


def typed(answers: pd.Series) -> tuple[pd.Series, str | None, list[str]]:
    """Reads the answers as numbers if every one of them is a number.

    Returns:
        The answers, the task if it is clear from amounts such as $1,250, and
        notes on what was a guess.
    """
    # Some files give 1.0 instead of 1 if another cell is blank.
    answers = _messy_text.whole(answers)
    plain = _columns.convert(answers.to_frame()).iloc[:, 0]
    if pd.api.types.is_numeric_dtype(plain) and plain.notna().all():
        return plain, None, []
    names = answers.astype(str).str.strip()
    for unit in dict.fromkeys(["", _written.unit(names)]):
        amounts, notes = _numbers(names, unit)
        # A few amounts, such as 5% and 19%, are a choice between them.
        few = amounts.nunique() < max(3, min(20, len(amounts) / 20))
        if amounts.notna().all() and not few:
            return amounts, "regression", notes
    names, notes = _named(names)
    return names, None, notes


def pointed(examples: list[str]) -> str:
    """Says how numbers such as 1.250 were read."""
    listed = ", ".join(examples[:3])
    return (
        f"The point in numbers such as {listed} was read as a decimal point. "
        "If it separates thousands, remove it"
    )


def doubts(given: pd.DataFrame, answers: pd.Series) -> list[str]:
    """Lists what the user has to check about the way cells were read.

    Args:
        given: Rows with an answer as they are in the file.
        answers: The answers as they were read.
    """
    found = []
    later = answers[answers.astype(str).str.casefold().isin(_LATER)]
    if len(later):
        words = " or ".join(later.unique())
        found.append(
            f"In {len(later):,} rows, {answers.name} is {words}, which was "
            "learned as an answer. Clear those cells if it means no answer yet"
        )
    unclear = []
    for name in given:
        shown = _words.plain(name, 60)
        if example := _messy_text.maybe_thousands(given[name]):
            unclear.append(f"{example} in {shown}")
        money = " and ".join(_messy_text.currencies(given[name]))
        if " and " in money:
            found.append(
                f"{shown} holds amounts in {money}, which were "
                "read as if they were the same. Write all in one currency"
            )
    if unclear:
        found.append(pointed(unclear))
    return found
