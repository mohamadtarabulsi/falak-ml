# SPDX-License-Identifier: SUL-1.0
"""Explains an estimated effect and its checks without jargon."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.effects import _estimates
from falak_ml.effects import _hidden
from falak_ml.effects import _treatments
from falak_ml.effects import _wording

_HOW = {
    "difference": "The groups were compared as they are.",
    "adjusted": "Straight lines account for the other columns.",
    "weighting": (
        "Rows count more when their treatment was unlikely, so that both "
        "groups look alike."
    ),
    "doubly_robust": (
        "Each row was compared with what similar rows of the other group "
        "would lead you to expect."
    ),
    "double_ml": (
        "The part of the outcome that the other columns don't predict was "
        "related to the part of the treatment that they don't predict."
    ),
}


@dataclasses.dataclass(frozen=True)
class Facts:
    """What the report needs to know about the table.

    Attributes:
        treatment: How the treatment was read.
        outcome: How the outcome was read.
        random: Whether chance decided who was treated.
        treated_only: Whether the effect is about treated rows only.
        rows: Rows with a treatment and an outcome.
        compared: Rows with counterparts in the other group.
        treated: Rows that got the treatment. Zero for amounts.
        usual: Outcome expected without the treatment.
        exposure: Shift caused by a hidden cause of full strength.
        notes: Automatic changes, in words.
    """

    treatment: _treatments.Reading
    outcome: _treatments.Reading
    random: bool
    treated_only: bool
    rows: int
    compared: int
    treated: int
    usual: float
    exposure: float
    notes: tuple[str, ...]

    def write(self, value: float) -> str:
        """Writes an effect in points for chances and in units otherwise."""
        if self.outcome.two:
            return _wording.number(100 * value)
        return _wording.number(value)

    @property
    def unit(self) -> str:
        """Names the unit of an effect."""
        points = " percentage points" if self.outcome.two else ""
        per = (
            "" if self.treatment.two else f" per unit of {self.treatment.name}"
        )
        return points + per

    @property
    def goal(self) -> str:
        """Names what is measured."""
        if not self.outcome.two:
            return self.outcome.name
        return f"the chance of {self.outcome.name}={self.outcome.labels[1]}"

    @property
    def cause(self) -> str:
        """Names what was done."""
        if not self.treatment.two:
            return self.treatment.name
        return f"{self.treatment.name}={self.treatment.labels[1]}"


def _answer(facts: Facts, estimate, level: float) -> list[str]:
    """States the effect, its range and whether it is clear."""
    low, high = estimate.bounds(level)
    effect = estimate.effect
    verb = "raised" if effect > 0 else "lowered"
    whom = " for the rows that got it" if facts.treated_only else ""
    size = facts.write(abs(effect)) + facts.unit
    lines = [
        f"{facts.cause} {verb} {facts.goal} by {size}{whom} "
        f"({_wording.span(low, high, level, facts.write)})."
    ]
    if facts.usual > 0 and facts.treatment.two and not facts.outcome.two:
        share = _wording.percent(abs(effect) / facts.usual)
        lines[0] += f" That is {share} of what it would have been without it."
    if not _wording.clear(low, high):
        lines.append(
            "The range includes zero, so there may be no effect at all."
        )
    return lines


def _raw(facts: Facts, raw: float, effect: float) -> str:
    """Splits the plain difference into the effect and the rest."""
    kind = "The plain difference between the groups is"
    if not facts.treatment.two:
        kind = "Without the other columns it would look like"
    text = f"{kind} {facts.write(raw)}{facts.unit}."
    if facts.random:
        return text
    who = "groups" if facts.treatment.two else "rows"
    return (
        f"{text} {facts.write(raw - effect)} of it is there because the {who} "
        "differed to begin with."
    )


def _rows(facts: Facts) -> str:
    """Says how many rows had something to be compared with."""
    lost, count, kind = facts.rows - facts.compared, facts.rows, "rows"
    if facts.treated_only:  # Only treated rows are ever left out then.
        count, kind = facts.treated, "treated rows"
    if not lost:
        return f"All {count:,} {kind} have comparable counterparts."
    return (
        f"{lost:,} of {count:,} {kind} have no counterpart in the other "
        "group and were left out. The answer says nothing about them."
    )


def _fake(facts: Facts, pretend: pd.DataFrame) -> str:
    """Says whether treatments that do nothing looked as if they did."""
    runs = len(pretend)
    middle, naive = pretend["effect"].mean(), pretend["difference"].mean()
    error = np.sqrt((pretend["error"] ** 2).mean() / runs)
    count = f"{runs} fake treatments" if runs > 1 else "a fake treatment"
    text = (
        f"Test with {count} that did nothing: the method finds "
        f"{facts.write(middle)} on average"
    )
    if not facts.random:
        text += f", the plain difference {facts.write(naive)}"
    if abs(middle) <= 3 * error:
        return f"{text}. Passed."
    return (
        f"{text}. FAILED: the true answer is zero, so expect the effect above "
        "to be off by about as much. More rows or your own learners may help."
    )


def _unseen(facts: Facts, estimate, hidden: pd.DataFrame, level) -> list[str]:
    """Says how strong an unseen cause would have to be."""
    low, high = estimate.bounds(level)
    need = _hidden.needed(estimate.effect, facts.exposure)
    lines = [
        "This is right only if every important reason for the treatment that "
        f"also changes {facts.outcome.name} is a column of the table. The "
        "data can't prove that.",
        "Columns that the treatment itself changed hide part of its effect. "
        'Leave them out by giving them the role "ignored".',
    ]
    text = (
        f"A hidden cause would have to explain {_wording.percent(need)} of "
        "what the columns leave open in both to bring the effect to zero"
    )
    if _wording.clear(low, high):
        edge = min(abs(low), abs(high))
        early = _hidden.needed(edge, facts.exposure)
        text += f", or {_wording.percent(early)} to make it unclear"
    lines.append(f"{text}.")
    if len(hidden):
        name, moved = hidden["input"].iat[0], hidden["shift"].iat[0]
        lines.append(
            f"One as strong as {name} would move the effect by up to "
            f"{facts.write(moved)}."
        )
    return lines


def explain(facts, estimates, chosen, pretend, hidden, level) -> str:
    """Writes the whole report."""
    estimate = estimates[chosen]
    lines = _answer(facts, estimate, level)
    if chosen != "difference":
        raw = estimates["difference"].effect
        lines.append(_raw(facts, raw, estimate.effect))
    lines += ["", "How: " + _HOW.get(chosen, f"With your method {chosen}.")]
    if facts.treatment.two:
        lines.append(_rows(facts))
    if len(pretend):
        lines.append(_fake(facts, pretend))
    lines += ["", "Watch out:"]
    if facts.random:
        lines.append(
            "- This is right only if chance alone decided who was treated and "
            "nobody dropped out afterwards."
        )
    else:
        lines += [
            f"- {line}" for line in _unseen(facts, estimate, hidden, level)
        ]
    lines += [f"- {note}" for note in facts.notes]
    return "\n".join(lines)


def by_group(
    pulls: pd.DataFrame, frame: pd.DataFrame, column: str, level: float
) -> pd.DataFrame:
    """Averages the effect within each value of a column."""
    if column not in frame:
        raise ValueError(f"Missing columns: {[column]}")
    if len(frame) <= pulls["row"].max():
        raise ValueError("Pass the same table as in fit, in the same order")
    labels = frame[column].iloc[pulls["row"]].to_numpy()
    if pd.Series(labels).nunique() > 50:
        raise ValueError(f"{column!r} has over 50 values. Group it first.")
    rows = []
    for label, values in pulls["pull"].groupby(labels):
        count = len(values)
        if count < 2:
            continue
        error = float(values.std() / np.sqrt(count))
        found = _estimates.Estimate(float(values.mean()), error, count - 1)
        rows.append((label, count, found.effect, *found.bounds(level)))
    return pd.DataFrame(rows, columns=[column, "rows", "effect", "low", "high"])
