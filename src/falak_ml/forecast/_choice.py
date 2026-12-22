# SPDX-License-Identifier: SUL-1.0
"""Explains why a blend or a single model was deployed."""

from collections import abc
import dataclasses
import math

import pandas as pd
from scipy import stats

MINIMUM = 3
CONFIDENCE = 0.9
_PARTS = 10**9


@dataclasses.dataclass(frozen=True)
class Choice:
    """The evidence behind the deployed weights. Print it to read the reason.

    Attributes:
        reason: One or two sentences that explain the weights.
        preferred: Candidate kept unless a rival clearly wins, if any.
        dates: Past forecast dates that compared the two.
        gain: Share of the preferred candidate's error that the rival saved.
        confidence: Probability that the saving is not luck, from a one-sided
            paired t test over dates.
    """

    reason: str
    preferred: str | None = None
    dates: int = 0
    gain: float | None = None
    confidence: float | None = None

    def __str__(self) -> str:
        return self.reason


def describe(counts: abc.Mapping[str, int]) -> str:
    """Spells out the members of a blend with their shares."""
    total = sum(counts.values())
    names = [name for name, count in counts.items() if count]
    if len(names) == 1:
        return names[0]
    parts = [f"{name} ({counts[name] / total:.0%})" for name in names]
    listed = ", ".join(parts[:-1])
    return f"a blend of {listed} and {parts[-1]}"


def _checked(weights, candidates) -> dict[str, float]:
    """Requires known names and usable numbers."""
    if not isinstance(weights, abc.Mapping) or not weights:
        raise ValueError("weights must map candidate names to numbers")
    unknown = sorted(set(weights) - set(candidates), key=str)
    if unknown:
        raise ValueError(f"Unknown candidates in weights: {unknown}")
    values = {name: float(value) for name, value in weights.items()}
    if any(not 0 <= value < math.inf for value in values.values()):
        raise ValueError("weights must be finite and nonnegative")
    if not any(values.values()):
        raise ValueError("weights need at least one positive number")
    return values


def fixed(weights, candidates) -> tuple[dict[str, int], Choice]:
    """Turns weights set by the user into votes."""
    values = _checked(weights, candidates)
    total = sum(values.values())
    counts = {
        name: max(1, round(_PARTS * value / total))
        for name, value in values.items()
        if value
    }
    shared = math.gcd(*counts.values())
    counts = {name: count // shared for name, count in counts.items()}
    return counts, Choice(f"You chose {describe(counts)}.")


def _dates(count: int) -> str:
    return f"{count} past date" + ("" if count == 1 else "s")


def lowest(counts, dates, preferred=None) -> Choice:
    """Explains a choice by past error alone."""
    leader = describe(counts)
    if len(counts) > 1:
        leader = leader[0].upper() + leader[1:]
    reason = f"{leader} had the lowest error over {_dates(dates)}."
    return Choice(reason, preferred, dates)


def scarce(preferred, dates) -> Choice:
    """Explains why too few dates cannot replace the preferred candidate."""
    reason = (
        f"Kept {preferred}. Replacing it takes at least {MINIMUM} past dates, "
        f"and there were {dates}."
    )
    return Choice(reason, preferred, dates)


def duel(losses: pd.DataFrame, rival: str) -> tuple[bool, Choice]:
    """Tests with 90% confidence that a rival beats the preferred candidate.

    Series share shocks on a date, so each date counts as one observation.

    Args:
        losses: One row per date, with the loss of the preferred candidate in
            the first column and that of the rival in the second.
        rival: Description of the blend or model with the lowest error.

    Returns:
        Whether the rival wins, and the explanation.
    """
    preferred, count = losses.columns[0], len(losses)
    if count < MINIMUM:
        return False, scarce(preferred, count)
    gains = losses.iloc[:, 0] - losses.iloc[:, 1]
    share = gains.sum() / losses.iloc[:, 0].sum() if gains.any() else 0.0
    error = gains.sem()
    if error > 0:
        confidence = float(stats.t.cdf(gains.mean() / error, count - 1))
    else:
        confidence = float(gains.mean() > 0)
    wins = confidence > CONFIDENCE
    change = f"{abs(share):.1%} " + ("lower" if share > 0 else "higher")
    if wins:
        reason = (
            f"Replaced {preferred} with {rival}. On {_dates(count)} that did "
            f"not shape the choice, its error was {change}."
        )
    else:
        reason = (
            f"Kept {preferred}. On {_dates(count)} that did not shape the "
            f"choice, the error of {rival} was {change}. That is not clear "
            "enough to switch."
        )
    return wins, Choice(reason, preferred, count, float(share), confidence)


def decode(data) -> Choice | None:
    """Restores the explanation stored with a predictor."""
    if data is None:
        return None
    choice = Choice(**data)
    numbers = (choice.gain, choice.confidence)
    if (
        not isinstance(choice.reason, str)
        or not isinstance(choice.preferred, str | None)
        or not isinstance(choice.dates, int)
        or any(not isinstance(value, float | None) for value in numbers)
    ):
        raise ValueError("Invalid explanation of the deployed blend")
    return choice
