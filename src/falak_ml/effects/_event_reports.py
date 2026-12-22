# SPDX-License-Identifier: SUL-1.0
"""Explains the effect of an event in plain sentences."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.effects import _event_runs
from falak_ml.effects import _wording

_HOW = {
    "before_after": "The average of the same number of periods before.",
    "forecast": "A forecast from the series' own past.",
    "forecast_yearly": "A forecast from its own past with yearly seasons.",
    "same_change": "The average change of the other places.",
    "synthetic_control": "A mix of other places that matched it before.",
    "synthetic_did": (
        "A mix of other places that moved like it before, moved to its level."
    ),
    "augmented": (
        "A mix of other places that matched it before, corrected by a "
        "regression."
    ),
}


@dataclasses.dataclass(frozen=True, eq=False)
class Facts:
    """What the report needs besides the numbers.

    Attributes:
        places: Names of the places with the event.
        start: First date with the event, in words.
        values: Number of measured values over all places.
        compared: Number of comparison places.
        relative: Whether places were compared relative to their size.
        weights: Weight of each comparison place, largest first.
        notes: Automatic changes, in words.
    """

    places: tuple
    start: str
    values: int
    compared: int
    relative: bool
    weights: pd.DataFrame
    notes: tuple[str, ...]


def bounds(result, pretend: pd.DataFrame, level: float) -> tuple[float, float]:
    """Returns the range that events without any effect would stay in."""
    misses = _event_runs.margin(pretend["ratio"].to_numpy(), level)
    width = float(misses * result.miss)
    return result.effect - width, result.effect + width


def _answer(facts: Facts, result, usual: float, ends, level) -> list[str]:
    """States the effect per period and whether it is clear."""
    verb = "raised" if result.effect > 0 else "lowered"
    each = " per place" if len(facts.places) > 1 else ""
    share = ""
    if usual > 0:
        share = f", or {_wording.percent(abs(result.effect) / usual)}"
    text = (
        f"The event {verb} {_wording.listed(facts.places)} by "
        f"{_wording.number(abs(result.effect))} per period{each}{share} "
        f"({_wording.span(*ends, level)})."
    )
    if _wording.clear(*ends):
        return [text]
    return [text, "The range includes zero, so there may be no effect at all."]


def _checked(result, pretend: pd.DataFrame) -> str:
    """Compares the effect with events that never happened."""
    if pretend.empty:
        return ""
    ratio = abs(result.effect / result.miss)
    larger = int((pretend["ratio"].abs() >= ratio).sum())
    elsewhere = int((pretend["kind"] == "place").sum())
    earlier = len(pretend) - elsewhere
    where = {
        "at places without the event": elsewhere,
        "at earlier dates": earlier,
    }
    tried = " and ".join(
        f"{count} {place}" for place, count in where.items() if count
    )
    return (
        f"Test with events that never happened, {tried}: "
        f"{larger} of {len(pretend)} looked as large as this one."
    )


def explain(facts, results, pretend, board, used, actual, level) -> str:
    """Writes the whole report."""
    result = results[used]
    runs = pretend[pretend["model"] == used]
    ends = bounds(result, runs, level)
    lines = _answer(facts, result, actual - result.effect, ends, level)
    naive = results["before_after"].effect
    if used != "before_after":
        lines.append(
            "Comparing before and after alone would say "
            f"{_wording.number(naive)}."
        )
    lines += [
        "",
        "Without the event: "
        + _HOW.get(used, f"Your model {used}, from the series' own past."),
        _checked(result, runs),
    ]
    if board["model"].iat[0] == "before_after":
        lines.append(
            "No model beat the plain average before the event on those tests."
        )
    if len(facts.weights) and used not in ("same_change", "before_after"):
        top = facts.weights.head(3)
        named = [
            f"{place} ({weight:.0%})"
            for place, weight in zip(top["unique_id"], top["weight"])
        ]
        lines.append(f"Most weight went to {_wording.listed(named)}.")
    lines += ["", "Watch out:"]
    lines += [f"- {line}" for line in _warnings(facts, runs, level)]
    return "\n".join(lines)


def _warnings(facts: Facts, runs: pd.DataFrame, level: float) -> list[str]:
    """Lists what could make the answer wrong."""
    lines = [
        "Anything else that changed at the same time and place counts as part "
        "of the event."
    ]
    if facts.compared:
        lines.append(
            "The other places must not feel the event. Leave out neighbors "
            "whose customers may have moved."
        )
    else:
        lines.append(
            "There were no other places to compare with, so a change that hit "
            "everyone looks like an effect."
        )
    if len(runs) < 1 / (1 - level):
        lines.append(
            f"Only {len(runs)} earlier or other windows were available, so "
            "the range itself is a rough guess."
        )
    if facts.relative:
        lines.append(
            "Places differ in size, so they were compared relative to their "
            "own average."
        )
    return [*lines, *facts.notes]


def scores(pretend: pd.DataFrame, results, used: str, level) -> pd.DataFrame:
    """Ranks models by how close they came to zero where nothing happened."""
    rows = []
    for name, runs in pretend.groupby("model", sort=False):
        low, high = bounds(results[name], runs, level)
        rows.append(
            {
                "model": name,
                "effect": results[name].effect,
                "low": low,
                "high": high,
                "error": float(np.sqrt(np.mean(runs["score"] ** 2))),
                "used": name == used,
            }
        )
    return pd.DataFrame(rows).sort_values("error", ignore_index=True)
