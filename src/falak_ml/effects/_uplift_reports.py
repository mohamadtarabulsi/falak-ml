# SPDX-License-Identifier: SUL-1.0
"""Scores models of the effect per row and explains the best one."""

import dataclasses

import numpy as np
import pandas as pd

from falak_ml.effects import _uplift_curve
from falak_ml.effects import _uplift_fit
from falak_ml.effects import _wording


@dataclasses.dataclass(frozen=True, eq=False)
class Scored:
    """Effects expected in rows that the models had not seen.

    Attributes:
        kept: Positions of the rows with counterparts in the other group.
        pulls: Noisy effect per row, right on average.
        expected: One column per model.
        choice: Effect expected by the model that was best on other folds.
        groups: Codes of rows that belong together, or None.
        gains: Average gain over one effect for all, by model.
        used: Name of the model that predict uses.
        cost: Cost of treating one row.
        folds: Fold of each row.
        seconds: Training time by model.
    """

    kept: np.ndarray
    pulls: np.ndarray
    expected: pd.DataFrame
    choice: np.ndarray
    groups: np.ndarray | None
    gains: dict[str, float]
    used: str
    cost: float
    folds: np.ndarray
    seconds: dict[str, float]

    @property
    def place(self) -> np.ndarray:
        """Ranks rows by the honest choice, best first."""
        return _uplift_curve.places(self.choice, self.folds)


def score(held: _uplift_fit.Held, rows, cost: float) -> Scored:
    """Compares the models and settles which one to use."""
    expected = held.expected.copy()
    if expected.shape[1] > 2:
        expected["blend"] = _uplift_fit.blend(held)
    full = dataclasses.replace(held, expected=expected)
    used, choice = _uplift_fit.pick(full)
    gains = {
        name: float(full.gains(expected[name].to_numpy()).mean())
        for name in expected
    }
    groups = None if rows.groups is None else rows.groups[held.kept]
    return Scored(
        held.kept,
        held.pulls,
        expected,
        choice,
        groups,
        gains,
        used,
        cost,
        held.folds,
        held.seconds | {"blend": sum(held.seconds.values())},
    )


def board(scored: Scored, level: float) -> pd.DataFrame:
    """Lists every model, best first."""
    rows = []
    for name, gain in scored.gains.items():
        place = _uplift_curve.places(
            scored.expected[name].to_numpy(), scored.folds
        )
        found = _uplift_curve.area(scored.pulls, place, scored.groups)
        low, high = found.bounds(level)
        rows.append(
            {
                "model": name,
                "gain": gain,
                "ranking": found.effect,
                "low": low,
                "high": high,
                "seconds": scored.seconds[name],
                "used": name == scored.used,
            }
        )
    table = pd.DataFrame(rows)
    return table.sort_values("gain", ascending=False, ignore_index=True)


def curve(scored: Scored, level: float) -> pd.DataFrame:
    """Lists the total change from treating the best tenth, fifth, ..."""
    return _uplift_curve.curve(scored.pulls, scored.place, level, scored.groups)


def policies(scored: Scored, level: float) -> pd.DataFrame:
    """Compares whom to treat after costs."""
    return _uplift_curve.policies(
        scored.pulls, scored.choice, scored.cost, level, scored.groups
    )


def _write(table):
    """Returns a function that writes effects in points or units."""
    factor = 100 if table.outcome.two else 1
    return lambda value: _wording.number(factor * value)


def _targets(table, scored: Scored, write, level) -> list[str]:
    """Says whether the ranking works and what it is worth."""
    ranked = _uplift_curve.area(scored.pulls, scored.place, scored.groups)
    low = ranked.bounds(level)[0]
    if scored.used == "same_for_all" or low <= 0:
        reason = (
            "No model predicts who reacts more than others"
            if scored.used == "same_for_all"
            else f"{scored.used} came first, but its ranking could be luck"
        )
        return [
            f"{reason}. Treat everyone or nobody, and don't pick customers "
            "by these predictions."
        ]
    lines = curve(scored, level).set_index("share")
    best, chance = lines.loc[0.3, ["effect", "at_random"]]
    everyone = lines.loc[1.0, "effect"]
    text = (
        f"The effect differs between rows, and {scored.used} predicts for "
        "whom. On unseen rows, treating the best 30% improves "
        f"{table.outcome.name} by {write(best)} per row of the table. A "
        f"random 30% improves it by {write(chance)} and everyone by "
        f"{write(everyone)}."
    )
    return [text, _advice(scored, write, level)]


def _advice(scored: Scored, write, level) -> str:
    """Compares the chosen rows with treating everyone."""
    found = policies(scored, level).set_index("treat")
    share, value, low, high = found.loc["chosen"]
    everyone = found.loc["everyone", "value"]
    price = f" after a cost of {write(scored.cost)} each" if scored.cost else ""
    return (
        f"Treating the {share:.0%} who should improve by more than "
        f"{write(scored.cost)} is worth {write(value)} per row{price} "
        f"({_wording.span(low, high, level, write)}), against "
        f"{write(everyone)} for everyone."
    )


def explain(table, scored, failures, random, sign, level) -> str:
    """Writes the whole report."""
    write = _write(table)
    points = " percentage points" if table.outcome.two else ""
    average = _uplift_curve.average(sign * scored.pulls, scored.groups)
    low, high = average.bounds(level)
    verb = "raises" if average.effect > 0 else "lowers"
    lines = [
        f"On average, {table.treatment.name}={table.treatment.labels[1]} "
        f"{verb} {table.outcome.name} by {write(abs(average.effect))}{points} "
        f"({_wording.span(low, high, level, write)}).",
        *_targets(table, scored, write, level),
        f"Scores come from {len(scored.pulls):,} rows no model was trained "
        "on.",
        "",
        "Watch out:",
    ]
    if random:
        lines.append(
            "- This assumes that chance alone decided who was treated."
        )
    else:
        lines.append(
            "- This is right only if every important reason for the treatment "
            f"that also changes {table.outcome.name} is a column of the "
            "table. Check the average with EffectEstimator first."
        )
    lines.append(
        "- The prediction for a single row is rough. Use it to choose groups, "
        "and leave a random part untreated to check the choice later."
    )
    lines += [f"- {note}" for note in table.notes]
    lines += [f"- {name} was left out: {why}" for name, why in failures.items()]
    return "\n".join(lines)
