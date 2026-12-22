# SPDX-License-Identifier: SUL-1.0
"""Checks joint holdouts and aligns target costs on the released grid."""

from __future__ import annotations

import numpy as np
import pandas as pd

from falak_ml.forecast import _joint_neural_data as datasets
from falak_ml.forecast import _ragged, _sample_weights
from falak_ml.forecast._neural_validation import _split, _weights
from falak_ml.forecast.data import read_data


def training(
    data,
    recipe,
    freq,
    known,
    static,
    categorical,
    past,
    sample_weight,
    validation_data,
    validation_weight,
    *,
    fitted_fields=None,
):
    """Combines validated splits and excludes costs from model inputs."""
    source = read_data(data)
    if validation_data is None:
        if validation_weight is not None:
            raise ValueError("validation_weight requires validation_data")
    else:
        if not recipe.validation_windows:
            raise ValueError(
                "validation_data requires positive validation_windows"
            )
        args = (
            freq,
            tuple(sorted(_ragged.names(known))),
            static,
            categorical,
            past,
        )
        train, fields = _ragged.checked_history(
            source, *args, sample_weight=sample_weight
        )
        holdout, _ = _ragged.checked_history(
            validation_data, *args, sample_weight=validation_weight
        )
        _split(train, holdout, recipe, fields)
        sample_weight = _weights(
            train, holdout, sample_weight, validation_weight
        )
        source = pd.concat([train, holdout], ignore_index=True).drop(
            columns=["origin", "n_train", "released_at"]
        )
    grid, frame, schema = datasets.training(
        source,
        recipe,
        freq,
        known,
        static,
        categorical,
        past,
        fitted_fields=fitted_fields,
    )
    frame = _sample_weights.align(source, frame, sample_weight)
    return grid, frame, schema, sample_weight


def _normalize(values, role):
    """Scales to mean one without overflowing on large finite costs."""
    largest = values.max()
    if largest <= 0:
        raise ValueError(f"Expected positive {role} weight on scored targets")
    relative = values / largest
    return relative / relative.mean()


def costs(recipe, history, splits, eligible, sample_weight):
    """Weights only eligible output windows, independently of validation."""
    if sample_weight is None:
        return eligible, None, None
    values = history.sort_values(["ds", "unique_id"])[sample_weight]
    weights = values.to_numpy(dtype=float).reshape(history["ds"].nunique(), -1)
    indices = (
        eligible.numpy()[:, None]
        + recipe.context
        + np.arange(recipe.block_size)
    )
    selected = weights[indices]
    if recipe.likelihood and not (selected == selected[:, :, :1]).all():
        raise ValueError(
            "Joint likelihood requires one shared weight per training date"
        )
    # Count duplicates from overlapping dates in the training objective.
    # Keep zero-cost observations available as context for later windows.
    positive = selected.any(axis=(1, 2))
    if not positive.any():
        raise ValueError("Expected positive training weight on scored targets")
    train_weights = np.zeros_like(weights)
    train_weights[indices[positive]] = _normalize(
        selected[positive], "training"
    )
    held_out = None
    if splits:
        start = splits[0][1]
        held_out = np.zeros_like(weights)
        held_out[start:] = _normalize(weights[start:], "validation")
    return eligible[positive], train_weights, held_out
