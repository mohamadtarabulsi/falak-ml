# SPDX-License-Identifier: SUL-1.0
"""Inspect measured search costs and choices from the original fit."""

import math

import pandas as pd
from sklearn import pipeline

from falak_ml.forecast import _local_recipes
from falak_ml.forecast import _target_change
from falak_ml.forecast.neural import _Neural
from falak_ml.forecast.regression import _Regression


def _seconds(record, stages):
    """Checks the wall time of every expected stage."""
    if not isinstance(record, dict) or record.keys() != stages:
        raise ValueError("Invalid predictor timing stages")
    for duration in record.values():
        if (
            not isinstance(duration, (int, float))
            or isinstance(duration, bool)
            or not 0 <= duration < math.inf
        ):
            raise ValueError("Invalid predictor timing value")


def decode(data, members, compared, calibrated, *, single=False):
    """Validates optional wall times of all compared models in an archive.

    Models outside members were compared but not trained for use.
    """
    if data is None:
        return None
    if not isinstance(data, dict) or data.keys() != compared:
        raise ValueError("Unexpected model names in predictor timings")
    stages = {"validation_seconds", "refit_seconds"}
    if single:
        stages.remove("validation_seconds")
    # Early archives did not store calibration predictions. A stripped
    # calibration block can still carry the original training times.
    if calibrated or any(
        isinstance(record, dict) and "calibration_seconds" in record
        for record in data.values()
    ):
        stages.add("calibration_seconds")
    for name, record in data.items():
        _seconds(record, stages if name in members else {"validation_seconds"})
    return data


def _estimator_name(recipe):
    if isinstance(recipe, _Neural):
        return recipe.architecture
    if not isinstance(recipe, _Regression):
        return _local_recipes.label(recipe)
    if _target_change.applied(recipe):
        return f"{_estimator_name(_target_change.undo(recipe))} on changes"
    estimator = recipe.estimator
    if isinstance(estimator, pipeline.Pipeline):
        return " + ".join(type(step).__name__ for _, step in estimator.steps)
    return type(estimator).__name__


def _strategy(recipe):
    if isinstance(recipe, _Neural):
        return "neural"
    if not isinstance(recipe, _Regression):
        return "joint" if _local_recipes.requires_panel(recipe) else "local"
    return recipe.strategy


def recipe_labels(fit):
    """Records display labels independently of loadable estimator payloads."""
    return {
        name: (_estimator_name(recipe), _strategy(recipe))
        for name, recipe in fit.recipes.items()
    }


def decode_labels(data, names):
    """Checks optional labels, preserving the saved candidate order."""
    if "labels" not in data:
        return dict.fromkeys(names, ("Unrecorded", "Unrecorded"))
    labels = data["labels"]
    if (
        not isinstance(labels, dict)
        or set(labels) != set(names)
        or any(
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(isinstance(text, str) and text for text in pair)
            for pair in labels.values()
        )
    ):
        raise ValueError("Invalid predictor labels")
    return {name: tuple(labels[name]) for name in names}


def describe(fit, leaderboard, weights, *, labels=None):
    """Adds training and blend metadata without rerunning a candidate."""
    records = []
    if labels is None:
        labels = recipe_labels(fit)
    for name, (estimator, strategy) in labels.items():
        timings = (fit.timings or {}).get(name, {})
        records.append(
            {
                "model": name,
                "estimator": estimator,
                "strategy": strategy,
                "weight": weights[name],
                "validation_seconds": timings.get(
                    "validation_seconds", math.nan
                ),
                "calibration_seconds": timings.get(
                    "calibration_seconds", math.nan
                ),
                "refit_seconds": timings.get("refit_seconds", math.nan),
            }
        )
    if leaderboard.empty:
        return pd.DataFrame(records)
    # The blend uses the already computed forecasts and holds no estimator.
    records.append(
        {
            "model": "ensemble",
            "estimator": "Weighted average",
            "strategy": "ensemble",
            "weight": math.nan,
        }
    )
    return leaderboard.merge(
        pd.DataFrame(records), on="model", how="left", validate="one_to_one"
    )
