# SPDX-License-Identifier: SUL-1.0
"""Reads the column to predict the way people fill it in."""

import pandas as pd

from falak_ml.assistant import _words
from falak_ml.forecast import _messy_text
from falak_ml.tables import _columns

# The word "none" can be an answer, such as a product without a defect.
# pylint: disable-next=protected-access
_OPEN = {*_messy_text._BLANK, *"–—", "#n/a", "n.a."} - {"none"}
_FEWEST = 20
_YES = {"yes", "y", "true"}
_NO = {"no", "n", "false"}


def _text(answers: pd.Series) -> pd.Series:
    """Writes answers as text, which is empty in blank cells."""
    return answers.astype(str).str.strip().mask(answers.isna(), "")


def waits(answers: pd.Series) -> pd.Series:
    """Finds rows without an answer, also those with a mark such as ?."""
    text = _text(answers)
    # Beside +, as in the result of a blood test, - is an answer.
    marks = _OPEN.difference("-–—") if text.eq("+").any() else _OPEN
    return text.str.lower().isin(marks)


def apart(
    frame: pd.DataFrame, target: str
) -> tuple[pd.DataFrame, pd.DataFrame, str | None]:
    """Separates rows with an answer from rows that wait for one.

    Returns:
        Both kinds of rows, and a note on marks such as ? for no answer.
    """
    blank = waits(frame[target])
    if (~blank).sum() < _FEWEST:
        raise ValueError(
            f"Only {(~blank).sum()} rows have a value in {target!r}. At least "
            f"{_FEWEST} are needed to learn from"
        )
    text, note = _text(frame[target]), None
    marked = text[blank & text.ne("")]
    if len(marked):
        used = " or ".join(marked.unique())
        note = (
            f"In {len(marked):,} of {len(frame):,} rows, {target} is {used}, "
            "which counts as no answer. If it is an answer, replace it by "
            "another word"
        )
    known, waiting = (
        frame[rows].reset_index(drop=True) for rows in (~blank, blank)
    )
    return known, waiting.drop(columns=target), note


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


def _named(answers: pd.Series) -> tuple[pd.Series, list[str]]:
    """Keeps answers as text, which must repeat to be learned from."""
    names, note = spelled(answers.astype(str).str.strip())
    counts = names.value_counts()
    if counts.iat[-1] < 2:
        odd = _columns.read_numbers(names).isna() | names.str.match(r"0\d")
        raise ValueError(
            "Answers must be numbers, or words that are in at least two rows "
            f"each. {names.name} holds {_words.plain(names[odd.idxmax()])!r}, "
            "which is not read as a number, and "
            f"{_words.plain(counts.index[-1])!r}, which is in one row only. "
            "Ask the user to correct or clear such cells, and to write dates "
            "as a number of days"
        )
    # Categories stay words, also where some of them are digits.
    return names.astype("category"), [note] if note else []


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
    if _messy_text.looks_numeric(answers):
        amounts, _, note = _messy_text.numbers(answers)
        # A few amounts, such as 5% and 19%, are a choice between them.
        few = amounts.nunique() < max(3, min(20, len(amounts) / 20))
        if amounts.notna().all() and not few:
            return amounts, "regression", [note] if note else []
    names, notes = _named(answers)
    return names, None, notes
