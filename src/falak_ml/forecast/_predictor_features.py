# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Copyright 2019 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# Adapted from AutoGluon 1.6.4 timeseries/utils/features.py. Changes: reserve
# Falak panel and release keys, static features, row weights and exclusions.
# Preserve the source order and require complete numeric past observations.
"""Discover past covariates without inferring availability from their values."""

from collections import abc

import pandas as pd

from falak_ml.forecast import _ragged, _types
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.history import _infer
from falak_ml.forecast.panel import _normalize, _RESERVED, planned

_FIELDS = frozenset(("ds", "unique_id", "y", "available_at", "known_at"))


def _declared(options, ignore):
    """Checks mutually exclusive input roles before taking the complement."""
    if "past" in options:
        raise ValueError("Use Predictor directly to set past explicitly")
    known = _ragged.names(options.get("known", ()))
    static = _ragged.names(options.get("static", ()))
    categorical = _ragged.names(options.get("categorical", ()))
    weight = options.get("sample_weight")
    weights = () if weight is None else (weight,)
    names = known + static + categorical + weights + _ragged.names(ignore)
    if any(
        not isinstance(name, str) or not name.strip() or name in _FIELDS
        for name in names
    ) or len(names) != len(set(names)):
        raise ValueError(
            "Use distinct column names for known, static, categorical, "
            "sample_weight and ignore, excluding panel and release fields"
        )
    return names


def discover(
    data: DataSource,
    freq: _types.Freq | None,
    ignore: abc.Sequence[str],
    options,
) -> tuple[pd.DataFrame, _types.Freq, tuple[str, ...]]:
    """Resolves a calendar and projects undeclared columns as past inputs."""
    names = _declared(options, ignore)
    source = read_data(data)
    required = ["ds", "y", *names]
    if options.get("known"):
        source = planned(source)
        required.append("known_at")
    elif "known_at" in source:
        raise ValueError("Declare known columns when supplying known_at")
    missing = pd.Index(required).difference(source.columns, sort=False)
    if len(missing):
        raise ValueError(
            f"Missing columns in training data: {missing.to_list()}"
        )
    assigned = _FIELDS.union(names)
    past = []
    for column in source.columns:
        if column in assigned:
            continue
        if (
            not isinstance(column, str)
            or not column.strip()
            or column in _RESERVED
            or column.endswith("_at")
        ):
            raise ValueError(
                f"Cannot infer a past role for {column!r}. Remove it or "
                "exclude unrelated metadata with ignore."
            )
        past.append(column)
    if freq is None:
        keys = _normalize(source, ()).reset_index(drop=True)
        freq = _infer(keys.sort_values(["unique_id", "ds"]))
    return source, freq, tuple(past)
