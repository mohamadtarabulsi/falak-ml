# SPDX-License-Identifier: SUL-1.0
"""Replay recursive predictions for origins inside one training fold."""

from collections import abc
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _global_design as design
from falak_ml.forecast import _pooled
from falak_ml.forecast import _validation
from falak_ml.forecast import pooled_features
from falak_ml.forecast.regression import _predict, _Regression


def steps(fitted: bool | int, strategy: str, past: abc.Sequence[str]) -> int:
    """Require a recursive model and a complete input path for longer runs."""
    if isinstance(fitted, bool):
        return int(fitted)
    if not isinstance(fitted, (int, np.integer)):
        raise TypeError("Expected a boolean or integer fitted option")
    count = _validation.positive(fitted, "fitted")
    if strategy != "recursive" or past:
        raise ValueError(
            "Integer fitted horizons require recursive models without past "
            "features. Use fitted=True to retain the training predictions."
        )
    return count


def _moments(
    model: _Regression,
    training: _pooled.Training,
    origin: np.ndarray,
    series: np.ndarray,
    features: np.ndarray,
) -> np.ndarray:
    """Seed expanding statistics using only the prefix at each origin."""
    spec = model.spec
    if not isinstance(spec, pooled_features.Features) or not {
        "mean",
        "std",
    }.intersection(spec.config.prefix):
        return np.empty((len(series), 0))
    count = origin + 1 - spec.config.offset
    if "mean" in spec.config.prefix:
        mean = features[:, spec.names.index("expanding_mean")]
    else:
        # A running mean is needed for updating variance even when the
        # estimator uses only the expanding standard deviation.
        averages = pd.DataFrame(training.targets.T).expanding().mean()
        mean = averages.to_numpy()[count - 1, series]
    state = [count, mean]
    if "std" in spec.config.prefix:
        std = features[:, spec.names.index("expanding_std")]
        state.append((count - 1) * np.square(std))
    return np.column_stack(state)


def replay(
    model: _Regression,
    learner: Any,
    group: design.Block,
    ids: tuple[str, ...],
    horizon: int,
    mask: np.ndarray | None,
    prediction: np.ndarray,
) -> abc.Iterator[pd.DataFrame]:
    """Advance from one-step fitted values without observing new targets."""
    training = group.training
    width = model.spec.width
    size, length = training.targets.shape
    if mask is None:
        series = np.repeat(np.arange(size), length - width)
        start = np.tile(np.arange(length - width), size)
    else:
        series, start = np.nonzero(mask)
    origin = start + width
    tail = np.lib.stride_tricks.sliding_window_view(
        training.targets, width, axis=1
    )[series, start]
    features = training.origins[series, start]
    state = _moments(model, training, origin, series, features)

    for lead in range(2, horizon + 1):
        # A missed release breaks the entire path from that origin even
        # when values for subsequent periods were available earlier.
        keep = origin + lead <= length
        if training.known_at is not None:
            target = origin[keep] + lead - 1
            release = training.known_at[series[keep], target]
            keep[keep] = release < training.availability_dates[origin[keep]]
        if not keep.any():
            break
        series = series[keep]
        origin = origin[keep]
        target = origin + lead - 1
        tail = np.column_stack((tail[keep, 1:], prediction[keep]))
        features, state = pooled_features.step(
            model.spec, tail, features[keep], state[keep]
        )
        history = np.column_stack((features, training.static[series]))
        prediction = _predict(learner, history, training.known[series, target])
        yield design.record(group, ids, lead, series, target, prediction)
