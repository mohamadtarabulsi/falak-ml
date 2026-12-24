# SPDX-License-Identifier: SUL-1.0
"""Counts yes, Yes and Y as one answer."""

from collections import abc

import pandas as pd

from falak_ml.forecast import _plain_words

YES = frozenset("1 1.0 yes y true t".split())
NO = frozenset("0 0.0 no n false f".split())
_SHORT = {"y": "yes", "n": "no"}


def _plain(text: str) -> str:
    """Leaves out capitals and extra spaces."""
    return " ".join(text.split()).casefold()


def _meanings(texts: abc.Iterable[str]) -> dict[str, str]:
    """Maps each text to what it stands for."""
    plain = {text: _plain(text) for text in texts}
    said = set(plain.values())
    # An n beside other words can be a grade or a code.
    if said <= YES | NO and said & YES and said & NO:
        return {text: str(word in YES) for text, word in plain.items()}
    # It is a no if both words are written out in other rows.
    if {"yes", "no"} <= said:
        return {text: _SHORT.get(word, word) for text, word in plain.items()}
    return plain


def _note(kept: dict[str, str]) -> str:
    """Says which spellings became which answer."""
    others: dict[str, dict[str, None]] = {}
    for text, name in kept.items():
        if text.strip() != name:
            others.setdefault(name, {})[text.strip()] = None
    if not others:
        return ""
    said = [
        f"{_plain_words.listed(list(texts), 4)} as {name}"
        for name, texts in others.items()
    ]
    listed = "; ".join(said[:4])
    return f"Different spellings count as one answer: {listed}."


def _kept(known: list[str], texts: list[str]) -> dict[str, str]:
    """Maps each text to the first one that means the same."""
    meanings = _meanings([*known, *texts])
    names = {meanings[text]: text.strip() for text in reversed(texts)}
    names |= {meanings[text]: text for text in reversed(known)}
    if len(names) < 2:
        return {text: text for text in texts}
    return {text: names[meanings[text]] for text in texts}


def merge(
    values: pd.Series, labels: abc.Iterable = ()
) -> tuple[pd.Series, str]:
    """Writes each answer in its most common spelling.

    Args:
        values: Answers without gaps. Only text is changed.
        labels: Spellings that a model knows, which come first.

    Returns:
        The answers, and a sentence if spellings were merged. Letters such as
        A and a stay apart if they are the only two answers.
    """
    counts = values.value_counts()
    known = [label for label in labels if isinstance(label, str)]
    if not all(isinstance(text, str) for text in counts.index):
        return values, ""
    kept = _kept(known, list(counts.index))
    if all(text == name for text, name in kept.items()):
        return values, ""
    return values.map(kept), _note(kept)
