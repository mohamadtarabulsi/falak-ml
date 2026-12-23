# SPDX-License-Identifier: SUL-1.0
"""Writes down what was decided for the user, why, and what else fitted."""

from collections import abc
import dataclasses
import pathlib

import pandas as pd

from falak_ml._commands import _asking
from falak_ml._commands import _guesses

NAME = "decisions.csv"
US, YOU = "Falak ML", "you"
_COLUMNS = ["decision", "choice", "by", "reason", "instead"]
_INSTEAD = 3
# Options that hold a column, with what the column is for.
_ROLES = {
    "--target": ("Column to predict", "answer"),
    "--treatment": ("Column that says who got it", "treated"),
    "--duration": ("Column with the time so far", "time"),
    "--event": ("Column that says if it happened", "event"),
    "--spend": ("Columns with the money spent", "channel"),
    "--sales": ("Column with the sales", "result"),
    "--actual": ("Column with what happened", "actual"),
    "--outcome": ("Column with the result", "result"),
}
_OTHERS = {
    "--time": ("Column that orders the rows", "later rows test the models"),
    "--live": ("Model in use", "it moves with what happened"),
    "--new": ("New model", "it moves with what happened, too"),
    "--chance": ("Column with the chances", "all its values can be chances"),
    "--returns": ("Results to judge", "they look like profits or returns"),
    "--horizon": ("How far ahead", "usual for this calendar"),
}


@dataclasses.dataclass(frozen=True)
class Decision:
    """One decision.

    Attributes:
        decision: What had to be decided.
        choice: What was chosen.
        by: Who chose, you or Falak ML.
        reason: Why.
        instead: What else fitted, the best first.
    """

    decision: str
    choice: str
    by: str
    reason: str
    instead: str = ""


def _taken(
    frame: pd.DataFrame,
    flag: str,
    blank: _asking.Blank | None,
    values: list[str],
) -> Decision:
    """Explains what was filled in for the user."""
    choice = ", ".join(values)
    if flag not in _ROLES:
        usual = (blank.prompt, "the usual answer") if blank else (flag, "")
        title, reason = _OTHERS.get(flag, usual)
        return Decision(title, choice, US, reason)
    title, role = _ROLES[flag]
    reasons = dict.fromkeys(_guesses.why(frame, name, role) for name in values)
    others = [n for n in _guesses.named(frame, role) if n not in values]
    instead = ", ".join(map(str, others[:_INSTEAD]))
    return Decision(title, choice, US, "; ".join(reasons), instead)


def _parts(question: _asking.Question, filled: list[list[str]]):
    """Pairs each option with its blank, if it had one, and its values."""
    found, flag = {}, ""
    # The first two parts are the command and the file.
    for part, values in list(zip(question.command, filled))[2:]:
        if isinstance(part, str) and part.startswith("--"):
            flag = part
        else:
            blank = None if isinstance(part, str) else part
            found.setdefault(flag, (blank, []))[1].extend(values)
    return found


def _answered(blank: _asking.Blank, values: list[str]) -> Decision:
    agreed = values == [blank.default]
    reason = "you agreed with the suggestion" if agreed else "you chose it"
    guesses = blank.likely or (blank.default,)
    instead = ", ".join(name for name in guesses if name not in values)
    return Decision(blank.prompt, ", ".join(values), YOU, reason, instead)


def chosen(
    questions: list[_asking.Question],
    number: int,
    filled: list[list[str]],
    asked: bool,
    frame: pd.DataFrame | None,
) -> list[Decision]:
    """Explains the question and what was filled in.

    Args:
        questions: Everything the file could answer.
        number: Place of the chosen question, from 1.
        filled: Values for each part of its command.
        asked: Whether the user filled in the blanks.
        frame: Table with numbers and dates read, or None for a model.
    """
    question = questions[number - 1]
    others = [
        other.text
        for other in questions
        if other is not question and other.command[0] != "find"
    ]
    reason = f"you picked number {number} of {len(questions)}"
    if question.why:
        reason += f". It was offered because {question.why}"
    instead = "; ".join(others[:_INSTEAD])
    rows = [Decision("Question", question.text, YOU, reason, instead)]
    for flag, (blank, values) in _parts(question, filled).items():
        if blank and asked:
            rows.append(_answered(blank, values))
        elif frame is not None:
            rows.append(_taken(frame, flag, blank, values))
    return rows


def unasked(rows: list[Decision]) -> list[Decision]:
    """Says that Falak ML picked the question, because it is the likeliest."""
    first = rows[0]
    _, _, offered = first.reason.partition(". It was offered because ")
    reason = "it is the likeliest question for such a table"
    reason += f", as {offered}" if offered else ""
    return [dataclasses.replace(first, by=US, reason=reason), *rows[1:]]


def late(found: abc.Mapping[str, str], dropped: list[str], asked: bool):
    """Explains what happened to columns that may be filled in late."""
    return [
        Decision(
            f"Column {name}",
            "left out" if name in dropped else "used",
            YOU if asked else US,
            f"it {why}, so it may only be known afterwards",
        )
        for name, why in found.items()
    ]


def lines(rows: list[Decision]) -> list[str]:
    """Writes the decisions that nobody asked the user about."""
    found = []
    for row in rows:
        if row.by == US:
            other = f" Instead: {row.instead}." if row.instead else ""
            reason = f" ({row.reason})" if row.reason else ""
            found.append(f"- {row.decision}: {row.choice}{reason}.{other}")
    return found


def _inside(folder: pathlib.Path) -> pd.DataFrame:
    """Reads what the command itself decided."""
    if (path := folder / NAME).exists():
        table = pd.read_csv(path, keep_default_na=False)
        # What the menu passed on is explained there.
        return table[table["by"] == US]
    if not (path := folder / "columns.csv").exists():
        return pd.DataFrame(columns=_COLUMNS)
    table = pd.read_csv(path, keep_default_na=False)
    table = table[table["note"] != "you chose it"]
    choice = "read as " + table["role"]
    return pd.DataFrame(
        {
            "decision": "Column " + table["name"].astype(str),
            "choice": choice.replace("read as ignored", "left out"),
            "by": US,
            "reason": table["note"].replace("", "its values say so"),
        }
    )


def _models(folder: pathlib.Path) -> list[Decision]:
    """Names the models in use, if the command compared some."""
    path = folder / "leaderboard.csv"
    table = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not {"model", "weight"} <= {*table}:
        return []
    used = table["weight"] > 0
    shares = [
        f"{name} {weight:.0%}"
        for name, weight in table.loc[used, ["model", "weight"]].to_numpy()
    ]
    reason = "the lowest error of the models on rows they weren't trained on"
    others = ", ".join(table.loc[~used, "model"][:_INSTEAD])
    return [Decision("Models used", ", ".join(shares), US, reason, others)]


def save(folder: pathlib.Path, rows: list[Decision]) -> None:
    """Writes every decision into the folder with the results.

    Args:
        folder: Results of the command, which may hold its own decisions.
        rows: What was decided before the command ran.
    """
    inside = _inside(folder)
    known = [row.decision for row in rows]
    table = pd.concat(
        [
            pd.DataFrame(rows),
            inside[~inside["decision"].isin(known)],
            pd.DataFrame(_models(folder)),
        ]
    )
    table = table.reindex(columns=_COLUMNS).fillna("")
    table.to_csv(folder / NAME, index=False)
