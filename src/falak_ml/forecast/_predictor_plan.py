# SPDX-License-Identifier: SUL-1.0
"""Shared deployment checks for selected or pre-specified models."""

from collections import abc

import numpy as np
import pandas as pd

from falak_ml.forecast import _count_recipes
from falak_ml.forecast import _input_scales as input_scales
from falak_ml.forecast import _output
from falak_ml.forecast import _predictor_presets
from falak_ml.forecast.neural import _Neural
from falak_ml.forecast.regression import _Regression


def validate_windows(calibration_windows):
    """Checks that held-out calibration uses whole nonnegative windows."""
    if not (
        isinstance(calibration_windows, (int, np.integer))
        and not isinstance(calibration_windows, (bool, np.timedelta64))
        and calibration_windows >= 0
    ):
        raise ValueError("calibration_windows must be a nonnegative integer")


def refused(config, recipe):
    """Names a training input that a local recipe would have to ignore."""
    if config.known_by_horizon and not _count_recipes.supports_leads(recipe):
        return "known_by_horizon"
    if config.sample_weight and not _count_recipes.supports_weight(recipe):
        return "sample_weight"
    return None


def _check(config, name, recipe):
    """Rejects a candidate that would ignore an input it was given."""
    if isinstance(recipe, _Neural):
        if recipe.output_chunk_shift:
            raise ValueError("Predictor cannot use neural output_chunk_shift")
        if config.known_by_horizon:
            raise ValueError("Neural candidates cannot use known_by_horizon")
    elif isinstance(recipe, _Regression):
        if config.known_by_horizon and recipe.strategy == "recursive":
            raise ValueError(
                f"{name!r} is recursive and cannot use known_by_horizon. "
                "Make it a direct or stacked regression"
            )
    else:
        option = refused(config, recipe)
        if option is not None:
            raise ValueError(
                f"Local candidates cannot use {option}. Remove {name!r} or "
                "replace it with a direct or stacked regression"
            )


def lineup(config, models):
    """Checks each recipe against the requested feature roles."""
    candidates = {
        name: (
            input_scales.enable(item) if isinstance(item, _Regression) else item
        )
        for name, item in _output.lineup(models).items()
    }
    for name, item in candidates.items():
        _check(config, name, item)
    return candidates


def empty_validation():
    """Defines the schema for a direct fit without any selection scores."""
    return pd.DataFrame(
        columns=[
            "unique_id",
            "ds",
            "model",
            "prediction",
            "origin",
            "horizon",
            "reference",
            "actual",
            "available_at",
            "train_end",
            "n_train",
            "bridge",
        ]
    )


def selection_history(history, width):
    """Trims the panel to a common, fully released selection prefix."""
    if not width:
        return history
    series = history.groupby("unique_id")
    if series.size().min() <= width:
        raise ValueError("Not enough history for calibration_windows")
    start = history.loc[
        series.cumcount(ascending=False) == width - 1, "ds"
    ].min()
    # An out-of-order release blocks the rest of that series. Trim all
    # series to the same date so the blend sees a common set of origins.
    cutoff = history.loc[history["available_at"] >= start, "ds"].min()
    prefix = history[history["ds"] < cutoff]
    if prefix["unique_id"].nunique() != series.ngroups:
        raise ValueError("Not enough released history before calibration")
    return prefix


def _filter(models, exclude, preset):
    """Validates omissions before any candidate is trained."""
    if (
        isinstance(exclude, (str, bytes))
        or not isinstance(exclude, abc.Sequence)
        or any(
            not isinstance(name, str) or not name.strip() for name in exclude
        )
        or len(set(exclude)) != len(exclude)
    ):
        raise ValueError("exclude must be a sequence of unique model names")
    if not exclude:
        return models
    candidates = _output.lineup(models)
    missing = set(exclude).difference(candidates)
    if preset is not None:
        # A staggered panel can be too short for some members of a preset.
        missing.difference_update(_predictor_presets.names(preset))
    if missing:
        raise ValueError(f"Unknown models in exclude: {sorted(missing)}")
    selected = {
        name: recipe
        for name, recipe in candidates.items()
        if name not in exclude
    }
    if not selected:
        raise _predictor_presets.NoAvailableModels(
            "exclude removed every available model"
        )
    return selected


def prepare(
    config,
    history,
    models,
    windows,
    step,
    cutoffs,
    preset,
    calibration_windows,
    exclude,
):
    """Constructs the same selection prefix and lineup for previews and fits."""
    validate_windows(calibration_windows)
    width = int(calibration_windows) * config.horizon
    prefix = selection_history(history, width)
    if models is None:
        models = _predictor_presets.recipes(
            config, prefix, windows, step, cutoffs, preset
        )
    elif preset is not None:
        raise ValueError("Pass either models or preset")
    return prefix, lineup(config, _filter(models, exclude, preset))
