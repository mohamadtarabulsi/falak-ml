# SPDX-License-Identifier: SUL-1.0
"""Runs the chosen methods on one table and repeats them on fake treatments."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.effects import _estimates
from falak_ml.effects import _learners
from falak_ml.effects import _nuisances
from falak_ml.effects import _scores

_METHODS = {
    "difference": _scores.difference,
    "adjusted": _scores.adjusted,
    "weighting": _scores.weighting,
    "doubly_robust": _scores.doubly_robust,
    "double_ml": _scores.double_ml,
}
# Chances outside this range have almost no counterpart in the other group.
EDGE = 0.02


@dataclasses.dataclass(frozen=True)
class Design:
    """How rows were treated and how to compare them.

    Attributes:
        share: Known chance of treatment per row, or None if unknown.
        treated_only: Whether to measure the effect on treated rows only.
        learners: Models for outcome and treatment.
        folds: Number of parts that take turns as unseen rows.
        jobs: Folds to train at once.
    """

    share: np.ndarray | None
    treated_only: bool
    learners: dict[str, _learners.Learner]
    folds: int
    jobs: int | None


def names(two: bool, random: bool) -> tuple[list[str], str]:
    """Returns the methods to compare by default and the one to trust."""
    if not two:
        chosen = "adjusted" if random else "double_ml"
        return list(dict.fromkeys(["difference", "adjusted", chosen])), chosen
    if random:
        return ["difference", "adjusted", "doubly_robust"], "adjusted"
    return list(_METHODS), "doubly_robust"


def _own_lineup(models: abc.Mapping) -> tuple[dict, str]:
    """Puts the user's functions next to the plain difference."""
    if not models or not all(map(callable, models.values())):
        raise ValueError("Expected a mapping of names to functions")
    return {"difference": _scores.difference, **models}, next(iter(models))


def lineup(models, two: bool, random: bool) -> tuple[dict, str]:
    """Settles which methods run and which one gives the answer.

    No method can be scored on its answer, because the true effect is not in
    the data. The choice follows from how the treatment was given.
    """
    if isinstance(models, abc.Mapping):
        return _own_lineup(models)
    usual, best = names(two, random)
    chosen = usual if models is None else list(models)
    if not chosen or set(chosen).difference(_METHODS):
        raise ValueError(f"Expected models from {tuple(_METHODS)}")
    if not two and set(chosen) & {"weighting", "doubly_robust"}:
        raise ValueError("Amounts need difference, adjusted or double_ml")
    kept = dict.fromkeys(["difference", *chosen])
    used = best if best in chosen else chosen[-1]
    return {name: _METHODS[name] for name in kept}, used


def _guesses(rows, design: Design, learners, splits) -> _nuisances.Guesses:
    """Predicts unseen rows and puts known chances in place of guesses."""
    found = _nuisances.guess(rows, learners, splits, design.jobs)
    if design.share is None:
        return found
    return dataclasses.replace(found, chance=design.share)


def _straight(rows, design: Design, splits) -> _nuisances.Guesses:
    """Predicts with straight lines and ignores who was likely treated."""
    lines = _learners.lineup(None)
    lines = {name: lines[name] for name in ("average", "linear")}
    found = _guesses(rows, design, lines, splits)
    if design.share is None and rows.two:
        same = np.full(len(rows), rows.treatment.mean())
        found = dataclasses.replace(found, chance=same)
    return found


def _own(function, comparison) -> _estimates.Estimate:
    """Asks the user's function for an effect and its standard error."""
    rows = comparison.rows
    found = function(
        rows.frame.copy(), rows.treatment.copy(), rows.outcome.copy()
    )
    if np.shape(found) != (2,) or not np.isfinite(found).all():
        raise ValueError(
            "A function must return the effect and its standard error"
        )
    return _estimates.Estimate(float(found[0]), float(found[1]))


@dataclasses.dataclass(frozen=True, eq=False)
class Round:
    """Every method applied to one random split.

    Attributes:
        estimates: Effect by method.
        kept: Rows that have counterparts in the other group.
        treatment: Treatment of every row.
        chance: Predicted chance or amount of treatment of every row.
        comparison: Those rows with their predictions, for later checks.
        pulls: One value per kept row whose average is the effect.
    """

    estimates: dict[str, _estimates.Estimate]
    kept: np.ndarray
    treatment: np.ndarray
    chance: np.ndarray
    comparison: _scores.Comparison
    pulls: np.ndarray


def _comparable(rows, chance, design: Design) -> np.ndarray:
    """Finds rows that could have been in the other group."""
    kept = np.ones(len(rows), dtype=bool)
    if rows.two and design.share is None:
        kept = chance <= 1 - EDGE
        if not design.treated_only:
            kept &= chance >= EDGE
    return kept


def _take(guesses: _nuisances.Guesses, kept) -> _nuisances.Guesses:
    return _nuisances.Guesses(
        guesses.untreated[kept],
        guesses.treated[kept],
        guesses.chance[kept],
    )


def _pulls(comparison: _scores.Comparison) -> np.ndarray:
    """Returns the effect seen in each row, with a lot of noise."""
    guesses = comparison.guesses
    if comparison.rows.two:
        return _scores.pulls(
            comparison, guesses.untreated, guesses.treated, guesses.chance
        )
    outcome, treatment = _scores.leftover(comparison)
    return outcome * treatment / np.mean(treatment**2)


def run(rows, methods, design: Design, seed: int) -> Round:
    """Applies the methods to one random split of the rows."""
    splits = rows.split(design.folds, seed)
    guesses = _guesses(rows, design, design.learners, splits)
    kept = _comparable(rows, guesses.chance, design)
    check(rows, kept, design.folds)
    comparison = _scores.Comparison(
        rows.take(kept), _take(guesses, kept), design.treated_only
    )
    found = {}
    for name, method in methods.items():
        if name == "adjusted":
            lines = _straight(rows, design, splits)
            found[name] = method(
                _scores.Comparison(rows, lines, design.treated_only)
            )
        elif name == "difference":
            found[name] = method(_scores.Comparison(rows, guesses))
        elif name in _METHODS:
            found[name] = method(comparison)
        else:
            found[name] = _own(method, comparison)
    return Round(
        found,
        kept,
        rows.treatment,
        guesses.chance,
        comparison,
        _pulls(comparison),
    )


def check(rows: _nuisances.Rows, kept: np.ndarray, folds: int) -> None:
    """Stops when hardly any row has a counterpart."""
    if not rows.two:
        return
    counts = np.bincount(rows.treatment[kept].astype(int), minlength=2)
    if counts.min() >= max(folds, 10):
        return
    raise ValueError(
        f"Only {counts[1]} treated and {counts[0]} untreated rows are "
        "comparable. The inputs nearly decide who is treated, so these data "
        "can't show the effect. Leave out inputs that restate the treatment, "
        "or collect rows where similar cases were treated differently."
    )


def _fake(rows, chance: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Draws a treatment that depends on the inputs and on nothing else."""
    if not rows.two:
        return chance + rng.permutation(rows.treatment - chance)
    draws = rng.uniform(size=len(rows))
    if rows.groups is not None:
        spread = pd.Series(rows.treatment).groupby(rows.groups).nunique()
        if spread.max() == 1:  # Whole groups were treated, so fake whole ones.
            draws = draws[rows.groups % len(rows)]
    return (draws < chance).astype(float)


def pretend(
    rows: _nuisances.Rows,
    first: Round,
    method: tuple[str, abc.Callable],
    design: Design,
    runs: int,
) -> pd.DataFrame:
    """Hands out fake treatments with the same chances, which do nothing.

    A sound method finds an effect near zero, while the plain difference
    shows how much the groups differ to begin with.
    """
    chance = first.comparison.guesses.chance
    rows = rows.take(np.flatnonzero(first.kept))
    if design.share is not None:
        design = dataclasses.replace(design, share=design.share[first.kept])
    methods = {"difference": _scores.difference, method[0]: method[1]}
    found = []
    for run_number in range(runs):
        fake = _fake(rows, chance, np.random.default_rng(run_number))
        faked = dataclasses.replace(rows, treatment=fake)
        done = run(faked, methods, design, run_number).estimates
        guess = done[method[0]]
        found.append(
            {
                "run": run_number + 1,
                "difference": done["difference"].effect,
                "effect": guess.effect,
                "error": guess.error,
            }
        )
    return pd.DataFrame(found, columns=["run", "difference", "effect", "error"])
