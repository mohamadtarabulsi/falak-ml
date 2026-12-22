# SPDX-License-Identifier: SUL-1.0
"""Turns predictions for unseen rows into one effect and its error."""

import dataclasses

import numpy as np

from falak_ml.effects import _estimates
from falak_ml.effects import _nuisances

# No row may count more than this many times as much as a sure one.
_SMALLEST = 0.01


@dataclasses.dataclass(frozen=True, eq=False)
class Comparison:
    """Treated and untreated rows with what was expected of each.

    Attributes:
        rows: Rows that can be compared.
        guesses: Predictions for those rows.
        treated_only: Whether to measure the effect on treated rows instead
            of on all of them.
    """

    rows: _nuisances.Rows
    guesses: _nuisances.Guesses
    treated_only: bool = False

    def estimate(self, effect: float, pull: np.ndarray) -> _estimates.Estimate:
        """Adds the error that follows from the pull of each row."""
        smallest = len(self.rows)
        if self.rows.two:
            smallest = int(np.bincount(self.rows.treatment.astype(int)).min())
        return _estimates.from_influence(
            effect, pull, smallest, self.rows.groups
        )


def _shares(comparison: Comparison, chance: np.ndarray):
    """Weighs rows so that both groups look like the target group.

    Returns:
        Weights of treated rows, of untreated rows and of every row in the
        target group. Each averages one.
    """
    treated = comparison.rows.treatment
    chance = np.clip(chance, _SMALLEST, 1 - _SMALLEST)
    target = treated if comparison.treated_only else np.ones(len(treated))
    aim = chance if comparison.treated_only else np.ones(len(treated))
    parts = treated * aim / chance, (1 - treated) * aim / (1 - chance), target
    return [part / part.mean() for part in parts]


def pulls(
    comparison: Comparison,
    untreated: np.ndarray,
    treated: np.ndarray,
    chance: np.ndarray,
) -> np.ndarray:
    """Returns one value per row whose average is the effect.

    Each value is the predicted effect corrected by the error of the
    prediction, weighted by how rare the row's treatment was. The average is
    right if either the outcome or the chance is predicted well.
    """
    ones, zeros, target = _shares(comparison, chance)
    outcome = comparison.rows.outcome
    return (
        target * (treated - untreated)
        + ones * (outcome - treated)
        - zeros * (outcome - untreated)
    )


def _averaged(comparison, untreated, treated, chance) -> _estimates.Estimate:
    """Averages the pulls and measures how each weighted part varies."""
    ones, zeros, target = _shares(comparison, chance)
    outcome = comparison.rows.outcome
    parts = (
        (target, treated - untreated),
        (ones, outcome - treated),
        (-zeros, outcome - untreated),
    )
    effect, pull = 0.0, np.zeros(len(outcome))
    for weight, values in parts:
        center = np.mean(weight * values) / np.mean(weight)
        effect += np.mean(weight) * center
        pull = pull + weight * (values - center)
    return comparison.estimate(effect, pull)


def _slope(comparison, outcome, treatment) -> _estimates.Estimate:
    """Divides leftover outcome by leftover treatment."""
    strength = np.mean(treatment**2)
    effect = np.mean(outcome * treatment) / strength
    pull = treatment * (outcome - effect * treatment) / strength
    return comparison.estimate(effect, pull)


def leftover(comparison: Comparison) -> tuple[np.ndarray, np.ndarray]:
    """Returns outcome and treatment minus what the inputs predict."""
    rows, guesses = comparison.rows, comparison.guesses
    return rows.outcome - guesses.usual, rows.treatment - guesses.chance


def exposure(comparison: Comparison, effect: float) -> float:
    """Returns how far a hidden cause of full strength moves the effect.

    This is the bias bound of Chernozhukov and others (2022), "Long Story
    Short: Omitted Variable Bias in Causal Machine Learning", before it is
    multiplied by the strength of the hidden cause.
    """
    rows, guesses = comparison.rows, comparison.guesses
    if not rows.two:
        outcome, treatment = leftover(comparison)
        noise = np.mean((outcome - effect * treatment) ** 2)
        return float(np.sqrt(noise / np.mean(treatment**2)))
    ones, zeros, target = _shares(comparison, guesses.chance)
    seen = np.where(rows.treatment == 1, guesses.treated, guesses.untreated)
    noise = np.mean((rows.outcome - seen) ** 2)
    chance = np.clip(guesses.chance, _SMALLEST, 1 - _SMALLEST)
    aim = chance / chance.mean() if comparison.treated_only else 1.0
    squares = (ones - zeros) ** 2
    # This version barely reacts to errors in the chance of treatment.
    steady = 2 * target * aim / (chance * (1 - chance)) - squares
    lever = max(steady.mean(), 0.1 * squares.mean())
    return float(np.sqrt(noise * lever))


def difference(comparison: Comparison) -> _estimates.Estimate:
    """Compares the groups as they are, or draws one line for amounts."""
    rows = comparison.rows
    if not rows.two:
        return _slope(
            comparison,
            rows.outcome - rows.outcome.mean(),
            rows.treatment - rows.treatment.mean(),
        )
    nothing = np.zeros(len(rows))
    share = np.full(len(rows), rows.treatment.mean())
    return _averaged(comparison, nothing, nothing, share)


def weighting(comparison: Comparison) -> _estimates.Estimate:
    """Counts rows more when their treatment was unlikely."""
    nothing = np.zeros(len(comparison.rows))
    return _averaged(comparison, nothing, nothing, comparison.guesses.chance)


def doubly_robust(comparison: Comparison) -> _estimates.Estimate:
    """Corrects predicted outcomes by weighted errors."""
    guesses = comparison.guesses
    return _averaged(
        comparison, guesses.untreated, guesses.treated, guesses.chance
    )


def double_ml(comparison: Comparison) -> _estimates.Estimate:
    """Relates what is left of the outcome to what is left of the treatment."""
    return _slope(comparison, *leftover(comparison))


def adjusted(comparison: Comparison) -> _estimates.Estimate:
    """Uses the method that fits the kind of treatment."""
    if comparison.rows.two:
        return doubly_robust(comparison)
    return double_ml(comparison)
