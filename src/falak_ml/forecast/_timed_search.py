# SPDX-License-Identifier: SUL-1.0
"""Compares quick models first when a search has a time limit."""

import warnings

import pandas as pd

from falak_ml.forecast import _callers

# Preset models from quick to slow, as measured on 12 to 200 series.
_QUICK_FIRST = (
    "ridge",
    "naive",
    "seasonal",
    "direct_ridge",
    "hist_boosting",
    "chronos",
    "ets",
    "theta",
    "dynamic_theta",
    "extra_trees",
    "auto_theta",
    "boosting",
    "direct_hist_boosting",
    "random_forest",
    "auto_ets",
    "dlinear",
    "gru",
)


def _quick_first(candidates: dict) -> dict:
    """Sorts the models of a preset by their usual running time."""
    places = {name: place for place, name in enumerate(_QUICK_FIRST)}
    names = sorted(candidates, key=lambda name: places.get(name, len(places)))
    return {name: candidates[name] for name in names}


def _warn(budget, untried: list[str]) -> None:
    """Names the models that the time limit left out of the comparison."""
    report = budget.report
    if untried and report is not None and report.stopped_by == "time_limit":
        names = ", ".join(untried)
        warnings.warn(
            f"time_limit ended the comparison after {report.elapsed:.0f} "
            f"seconds. Not tried: {names}. Raise time_limit to include them",
            stacklevel=_callers.depth(),
        )


def evaluate(budget, candidates, validate, objective, failures, preset: bool):
    """Collects validation rows, trying a preset's quick models first.

    Args:
        budget: Limits on seconds and on trials without improvement.
        candidates: Models by name, in the order of the results.
        validate: Forecasts the past dates with some of the models.
        objective: Scores that rank the models.
        failures: Collects models that raise errors, or None.
        preset: Whether the library picked the models, and not the user.
    """
    timed = budget.time_limit is not None
    lineup = _quick_first(candidates) if timed and preset else candidates
    rows = budget.evaluate(
        lineup, validate, objective.leaderboard, failures=failures
    )
    tried = {*rows["model"].unique(), *(failures or ())}
    _warn(budget, [name for name in lineup if name not in tried])
    if lineup is candidates:
        return rows
    parts = dict(list(rows.groupby("model", observed=True)))
    return pd.concat(
        [parts[name] for name in candidates if name in parts],
        ignore_index=True,
    )
