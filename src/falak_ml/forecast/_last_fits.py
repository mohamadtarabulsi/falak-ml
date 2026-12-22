# SPDX-License-Identifier: SUL-1.0
"""Calibrate the compared models and train them on the full history."""

import pandas as pd

from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _predictor_stages as layers


def _each(step, recipes, votes, failures):
    """Returns one result per model, without the unused models that fail."""
    if failures is None:
        return step(recipes)
    results = {}
    for name, model in recipes.items():
        try:
            results.update(step({name: model}))
        except Exception as error:  # pylint: disable=broad-exception-caught
            # The ensemble can't forecast without a model that has votes.
            if name in votes:
                raise
            failures[name] = errors.EstimatorFailure("refit", error).details
    return results


def run(calibrate, fit, recipes, votes, combine, *, failures, timings):
    """Finishes every compared model that the state keeps.

    Args:
        calibrate: Forecasts the calibration windows of a lineup, or None.
        fit: Trains a lineup on the full history.
        recipes: Compared models. Those that fail here are removed.
        votes: Ensemble votes by model name.
        combine: Blends one table per model using the votes.
        failures: Records of failed models or None to raise every error.
        timings: Seconds per model and stage.

    Returns:
        Trained members and the calibration rows with their blend or None.
    """
    held = None
    lineup = recipes
    if calibrate is not None:
        held = _each(
            lambda models: layers.frames(calibrate(models)),
            recipes,
            votes,
            failures,
        )
        lineup = {name: recipes[name] for name in held}
    members = _each(fit, lineup, votes, failures)
    for name in recipes.keys() - members.keys():
        del recipes[name]
        timings[name].pop("calibration_seconds", None)
    if held is not None:
        held = {name: held[name] for name in members}
        rows = [*held.values(), combine(held, votes)]
        held = pd.concat(rows, ignore_index=True)
    return members, held
