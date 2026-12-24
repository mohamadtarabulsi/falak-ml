# SPDX-License-Identifier: SUL-1.0
"""Orders the columns of a table as answers and says how each one did."""

import math

import pandas as pd

from falak_ml._commands import _guesses
from falak_ml.forecast import _column_roles
from falak_ml.forecast import _plain_words

# A column that the others give exactly is a copy or a sum, not a question.
_COPY = 0.99
_IDENTIFIERS = {"id", "ids", "uuid", "guid"}
_LAST = -9.0
_SHOWN = 12
# Being right in most rows says little if fewer rows have another answer.
_RARE = 0.1


def _place(points: float, name: object, better: float) -> float:
    """Rates a column by its name and by how well a quick model learned it.

    What the model can't learn is rarely worth more time, and what it learns
    without any error is mostly a copy.
    """
    learned = better if 0 < better <= _COPY else _LAST
    return _by_name(points, name) + learned


def _by_name(points: float, name: object) -> float:
    """Puts row numbers and other identifiers last."""
    words = {*_column_roles.words(str(name))}
    return points + (_LAST if words & _IDENTIFIERS else 0.0)


def order(frame: pd.DataFrame, tried: pd.DataFrame, first: str) -> list:
    """Lists the columns that can be answers, the likeliest first.

    The best guess by name stays first. The next ones also count by how well
    they can be predicted. In 159 public tables, the column that the owner
    named was among the first three in 107, and in 95 by name alone.

    Args:
        frame: Table with numbers and dates read from text.
        tried: Results of try_columns.
        first: Column to put first, or an empty text for the best guess.
    """
    usable = tried[tried["kind"].ne("")].set_index("column")["better"]
    ranked = _guesses.ranked(frame)
    names = [name for name in ranked if name in usable.index]
    names += [name for name in usable.index if name not in ranked]
    points = {name: ranked.get(name, 0.0) for name in names}
    if first not in points:
        # Something that gives the answer away may make it look like a copy.
        named = {name: _by_name(points[name], name) for name in names}
        first = max(names, key=named.__getitem__, default="")
    places = {name: _place(points[name], name, usable[name]) for name in names}
    return sorted(names, key=lambda n: (n == first, places[n]), reverse=True)


def why(frame: pd.DataFrame, name: str, better: float) -> str:
    """Explains why a column is trained fully."""
    reason = _guesses.why(frame, name, "answer")
    if better <= 0:
        return reason
    share = _plain_words.percent(better)
    return f"{reason}, a quick model avoids {share} of a simple guess's error"


def scores(held: pd.DataFrame) -> tuple[str, float, float, object]:
    """Judges predictions like try_columns does.

    Args:
        held: Held-out predictions of a TablePredictor.

    Returns:
        number or class, the error, the error of the simple guess, and what
        that guess always answers.
    """
    actual, prediction = held["actual"], held["prediction"]
    if any(str(name).startswith("chance of ") for name in held):
        usual = actual.value_counts().index[0]
        wrong = actual.astype(str) != prediction.astype(str)
        return "class", wrong.mean(), actual.ne(usual).mean(), usual
    usual = actual.median()
    error = (actual - prediction).abs().mean()
    return "number", error, (actual - usual).abs().mean(), usual


def _part(share: float) -> str:
    """Writes a share of the rows, and 100% only for all of them."""
    if share < 1 and round(share, 2) == 1:
        return f"{math.floor(1000 * share) / 10:.1f}%"
    return f"{share:.0%}"


def rare(held: pd.DataFrame, usual: object) -> list[str]:
    """Says how many of the rare answers a model names.

    A model that never expects fraud is right in nearly every row.

    Args:
        held: Held-out predictions of a TablePredictor.
        usual: What a simple guess always answers.
    """
    rest = held[held["actual"] != usual]
    if len(rest) > _RARE * len(held):
        return []
    named = (rest["actual"] == rest["prediction"]).sum()
    return [
        f"  Of the {len(rest):,} rows with another answer than {usual}, it "
        f"names {named:,}."
    ]


def sentence(kind: str, error: float, guess: float, usual: object = "") -> str:
    """Says how far off a model is, beside a guess that ignores the inputs."""
    always = "a simple guess"
    if kind == "class":
        always += f" ({usual})" if str(usual) else ""
        right, simple = 1 - error, 1 - guess
        return f"right in {_part(right)} of rows, {always} in {_part(simple)}"
    if str(usual):
        always += f" ({_plain_words.number(float(usual))})"
    off, simple = map(_plain_words.number, (error, guess))
    return f"off by {off} on average, {always} by {simple}"


def _several(lines: list[str]) -> list[str]:
    """Cuts a long list and points to the file with all of them."""
    if len(lines) <= _SHOWN:
        return lines
    more = f"  and {len(lines) - _SHOWN:,} more in answers.csv"
    return [*lines[:_SHOWN], more]


def others(tried: pd.DataFrame, names: list) -> list[str]:
    """Describes the columns that only the quick model looked at.

    Args:
        tried: Results of try_columns.
        names: Columns to describe, the likeliest first.
    """
    table = tried.set_index("column")
    quick = [
        f"  {name}: {sentence(row.kind, row.error, row.simple_guess)}"
        for name, row in zip(names, table.loc[names].itertuples())
    ]
    left = tried[tried["kind"].eq("")]
    noted = [
        f"  {name} {note}" for name, note in zip(left["column"], left["note"])
    ]
    lines = []
    if quick:
        lines += ["", "Every other column, after a quick look:"]
        lines += _several(quick)
    if noted:
        lines += ["", "Left out as answers:", *_several(noted)]
    return lines
