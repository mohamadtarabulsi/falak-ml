# SPDX-License-Identifier: SUL-1.0
"""Checks an explicit neural holdout before building any training windows."""

from __future__ import annotations

import dataclasses
import json

import pandas as pd

from falak_ml.forecast import _neural_categories as compact
from falak_ml.forecast import _neural_history
from falak_ml.forecast import _ragged
from falak_ml.forecast._neural_panel import _encode, _training_grid


def _split(train, holdout, recipe, schema):
    """Requires a common split and reserves every requested validation row."""
    first = train.groupby("unique_id")["origin"].max()
    groups = holdout.groupby("unique_id")
    if not first.index.equals(groups.size().index):
        raise ValueError(
            "validation_data must contain the same IDs as training"
        )
    _neural_history.check_ends(train)
    starts = groups["ds"].min()
    if not (starts == first).all():
        key = starts.index[starts != first][0]
        raise ValueError(
            "validation_data must immediately follow a common training end. "
            f"{key} starts at {starts[key]} instead of {first[key]}"
        )
    size = (
        recipe.output_chunk_shift
        + recipe.validation_windows * recipe.block_size
    )
    if (groups.size() != size).any():
        raise ValueError(f"validation_data needs exactly {size} rows per ID")
    fixed = schema.static + tuple(key for key, _ in schema.vocabulary)
    for key in fixed:
        expected = train.groupby("unique_id")[key].first()
        if not (groups[key].first() == expected).all():
            raise ValueError(f"Static feature {key} changed in validation_data")
    # Require every training target at the first issue, and every selection
    # label by deployment. Intermediate issues use release-aware rollouts.
    _neural_history.cutoff(train, schema, first.iloc[0])
    return _neural_history.cutoff(holdout, schema, holdout["origin"].max())


def _weights(train, holdout, sample_weight, validation_weight):
    """Aligns two optional cost columns without treating either as a feature."""
    if sample_weight is None and validation_weight is None:
        return None
    key = "__weight"
    while key in train or key in holdout:
        key += "_"
    train[key] = 1.0 if sample_weight is None else train.pop(sample_weight)
    holdout[key] = (
        1.0 if validation_weight is None else holdout.pop(validation_weight)
    )
    return key


def training(
    data,
    freq,
    known,
    static,
    categorical,
    past,
    recipe,
    sample_weight,
    validation_data,
    validation_weight,
):
    """Uses the training vocabulary and keeps validation out of optimization."""
    if not recipe.validation_windows:
        raise ValueError("validation_data requires positive validation_windows")
    args = freq, tuple(sorted(_ragged.names(known))), static, categorical, past
    train, schema = _ragged.checked_history(
        data, *args, sample_weight=sample_weight
    )
    holdout, _ = _ragged.checked_history(
        validation_data, *args, sample_weight=validation_weight
    )
    cutoff = _split(train, holdout, recipe, schema)
    ids = pd.Index(train["unique_id"].unique())
    train, schema = _neural_history.trainable(train, schema, ids, recipe, 0)
    if train["unique_id"].nunique() < len(ids):
        kept = holdout["unique_id"].isin(train["unique_id"])
        holdout = holdout[kept].reset_index(drop=True)
    key = _weights(train, holdout, sample_weight, validation_weight)
    frame = pd.concat([train, holdout], ignore_index=True).sort_values(
        ["unique_id", "ds"], ignore_index=True
    )
    _encode(frame, schema)
    schema = compact.encoding(schema, recipe.static_embeddings)
    signature = "validation:" + json.dumps(
        [dataclasses.asdict(schema), sample_weight, validation_weight]
    )
    grid = _training_grid(frame, schema, recipe.calendar, key)
    return grid, frame, signature, schema, cutoff
