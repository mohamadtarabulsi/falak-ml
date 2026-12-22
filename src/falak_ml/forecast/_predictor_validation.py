# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Copyright 2019 Amazon.com, Inc. or its affiliates. All Rights Reserved.
# Adapted from AutoGluon timeseries/configs/predictor_presets.py.
# Change: choose released-history windows for the best presets.
"""Resolve validation suffixes and release-aware automatic window counts."""

from typing import Literal

import pandas as pd

from falak_ml.forecast import _predictor_plan as plan
from falak_ml.forecast import _predictor_presets
from falak_ml.forecast import _short_lineups
from falak_ml.forecast import _validation

Windows = int | Literal["auto"] | None


def _part(config, data):
    """Allows training labels to arrive during the validation period."""
    return config.checked(data)[0]


def _join(config, data, tuning_data):
    """Checks the split before enforcing grid and feature rules across it."""
    train = _part(config, data)
    held = _part(config, tuning_data)
    if set(train["unique_id"]) != set(held["unique_id"]):
        raise ValueError("Expected the same IDs in data and tuning_data")
    starts = held.groupby("unique_id")["ds"].min()
    start = starts.min()
    if starts.nunique() != 1 or start <= train["ds"].max():
        raise ValueError("tuning_data must start together after training data")
    history = config.normalize(pd.concat([train, held], ignore_index=True))
    return history, start


def available(prefix, horizon, spacing, reserve=0):
    """Reserves two released horizons if possible, with one fold as fallback.

    The reserve counts earlier origins that each fold uses for calibration.
    """
    series = prefix.groupby("unique_id")
    positions = series.cumcount() + 1
    released = series["available_at"].cummax()
    minimum = series.size().min()
    dates = prefix["ds"].drop_duplicates()
    for required, limit in ((2 * horizon, 5), (1, 1)):
        if minimum >= required:
            # Every series must have received its entire required prefix
            # strictly before the earliest requested forecast date.
            latest = released[positions == required].max()
            remaining = int((dates > latest).sum()) - horizon
            remaining -= reserve * spacing
            if remaining >= 0:
                return min(limit, 1 + remaining // spacing)
    raise ValueError(
        "Insufficient released history for automatic windows. "
        f"{series.size().idxmin()} has {minimum} rows, and a forecast has "
        f"{horizon} steps. Set min_history to keep short series out of tests"
    )


def default_windows(windows, preset):
    """Chooses automatic validation for the largest presets."""
    if (
        windows is None
        and isinstance(preset, str)
        and preset in _predictor_presets.AUTOMATIC
    ):
        return "auto"
    return windows


def automatic_count(config, prefix, spacing, requirements):
    """Fits the shared origin count to the selection stage alone."""
    count = available(prefix, config.horizon, spacing)
    if requirements is not None:
        count = requirements.limit(config, prefix, count, spacing)
    return count


def resolve(
    config,
    data,
    tuning_data,
    windows,
    step,
    cutoffs,
    calibration,
    requirements=None,
):
    """Maps the requested split to the shared origin scheduler."""
    automatic = isinstance(windows, str) and windows == "auto"
    if tuning_data is None and not automatic:
        return config.normalize(data), windows, step, cutoffs
    if tuning_data is not None and (cutoffs is not None or windows is not None):
        raise ValueError("Pass tuning_data without windows or cutoffs")
    if cutoffs is not None:
        raise ValueError("Pass cutoffs without windows or step")
    plan.validate_windows(calibration)
    horizon = config.horizon
    spacing = horizon if step is None else _validation.positive(step, "step")
    width = horizon * int(calibration)
    if automatic:
        history = config.normalize(data)
        prefix = plan.selection(config, history, 1, step, None, width)
        count = automatic_count(config, prefix, spacing, requirements)
        return history, count, step, None

    history, start = _join(config, data, tuning_data)
    prefix = plan.selection_history(history, width)
    dates = prefix.loc[prefix["ds"] >= start, "ds"].drop_duplicates()
    if len(dates) < horizon:
        raise ValueError(
            "Expected a complete tuning_data horizon before calibration"
        )
    eligible = dates.iloc[: len(dates) - horizon + 1 : spacing]
    return history, None, None, pd.DatetimeIndex(eligible)


def _groups(config, data, tuning_data, windows, step, cutoffs, calibration):
    """Builds chronological groups separated by publication boundaries."""
    if tuning_data is not None or cutoffs is not None:
        raise ValueError("Staged windows replace tuning_data and cutoffs")
    if len(windows) < 2:
        raise ValueError("Staged windows need selection and evaluation counts")
    groups = tuple(
        _validation.positive(count, "stage windows") for count in windows
    )
    plan.validate_windows(calibration)
    horizon = config.horizon
    spacing = horizon if step is None else _validation.positive(step, "step")
    history = config.normalize(data)
    prefix = plan.selection_history(history, horizon * int(calibration))
    dates = pd.DatetimeIndex(prefix["ds"].unique()).sort_values()
    origins = []
    for count in reversed(groups):
        width = horizon + spacing * (count - 1)
        if len(dates) <= width:
            raise ValueError("Insufficient released history for staged windows")
        group = dates[-width::spacing][:count]
        origins.extend(group)
        # A boundary may need extra room for a late release from any ID.
        # Stop at the first blocked label, including out-of-order releases.
        blocked = prefix.loc[prefix["available_at"] >= group[0], "ds"].min()
        dates = dates[dates < blocked]
    return history, None, None, pd.DatetimeIndex(sorted(origins)), groups


def schedule(
    config,
    data,
    tuning_data,
    windows,
    step,
    cutoffs,
    calibration,
    requirements=None,
):
    """Resolves the requested split and warns if it rules out models."""
    if requirements is not None and cutoffs is None and tuning_data is None:
        windows = default_windows(windows, requirements.preset)
    options = config, data, tuning_data, windows, step, cutoffs, calibration
    groups = None
    if isinstance(windows, tuple):
        history, windows, step, cutoffs, groups = _groups(*options)
    else:
        history, windows, step, cutoffs = resolve(*options, requirements)
    if requirements is not None and requirements.models is None:
        windows = _short_lineups.settle(
            config, history, windows, step, cutoffs, calibration, requirements
        )
    return history, windows, step, cutoffs, groups
