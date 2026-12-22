# SPDX-License-Identifier: SUL-1.0
"""Converts original-unit adjustments into recursive lag and anchor updates."""

import dataclasses
from typing import Any

import numpy as np
import pandas as pd
from scipy import special

from falak_ml import _arrays
from falak_ml.forecast import _prediction_hooks as hooks
from falak_ml.forecast import _target_power
from falak_ml.forecast import _target_steps
from falak_ml.forecast import transforms


def levels(
    state: transforms._State, values: np.ndarray, transformer: Any
) -> np.ndarray:
    """Applies the fixed transformation before any differencing."""
    if transformer is not None:
        values = _target_power.column(transformer.transform, values)
    if state.power is not None:
        if np.any(values <= 0):
            raise ValueError("Box-Cox requires positive targets")
        return special.boxcox(values / state.power.unit, state.power.exponent)
    if state.log1p:
        if np.any(values <= -1):
            raise ValueError("log1p requires targets above -1")
        return np.log1p(values)
    return _target_steps.forward(state.stages, 0, values)


def advance(
    state: transforms._State, series: np.ndarray
) -> tuple[transforms._State, np.ndarray]:
    """Updates the final lag-sized blocks at each difference order."""
    anchors = []
    for index, anchor in enumerate(state.anchors, 1):
        combined = np.concatenate((anchor, series))
        lag = len(anchor)
        anchors.append(combined[-lag:].copy())
        series = _target_steps.forward(
            state.stages, index, combined[lag:] - combined[:-lag]
        )
    values = (series - state.center) / state.spread
    if not np.isfinite(values).all():
        raise ValueError("Expected finite transformed targets")
    return dataclasses.replace(state, anchors=anchors), values


def _step(
    state: transforms._State, value: float
) -> tuple[transforms._State, float]:
    """Undoes one step of differencing, retaining exact intermediate levels."""
    level = value * state.spread + state.center
    anchors = []
    for index in range(len(state.anchors), 0, -1):
        anchor = state.anchors[index - 1]
        if state.stages:
            level = _target_steps.inverse(
                state.stages, index, np.array([level])
            )[0]
        level += anchor[0]
        anchors.append(np.append(anchor[1:], level))
    restored = state.restore_levels(np.array([level]))[0]
    return dataclasses.replace(state, anchors=anchors[::-1]), restored


class Feedback:
    """Keeps a private path per ID and preserves the hook's exact outputs."""

    def __init__(
        self,
        callback: hooks.After,
        states: dict[str, transforms._State],
        transformer: Any,
        strategy: str,
    ) -> None:
        if not callable(callback):
            raise TypeError("Expected callable after_predict")
        self._callback = callback
        self._states = states.copy()
        self._transformer = transformer
        self._strategy = strategy
        self._outputs = []

    def __call__(self, series: pd.Series) -> pd.Series:
        """Applies the user's adjustment to one batch in original units."""
        names = series.index.get_level_values("unique_id").unique()
        raw = series.to_numpy().reshape(len(names), -1)
        restored = np.empty_like(raw)
        updated = {}
        for row, name in enumerate(names):
            state = self._states[name]
            if self._strategy == "stacked":
                restored[row] = state.invert(raw[row])
            else:
                updated[name], restored[row, 0] = _step(state, raw[row, 0])
        original = restored.ravel()
        if self._transformer is not None:
            original = _target_power.column(
                self._transformer.inverse_transform, original
            )
        if not np.isfinite(original).all():
            raise ValueError("Expected finite restored predictions")
        result = self._callback(
            pd.Series(
                original.copy(),
                index=series.index.copy(deep=True),
                name="prediction",
            )
        )
        if not isinstance(result, pd.Series) or not result.index.identical(
            series.index
        ):
            raise ValueError("after_predict must preserve index")
        adjusted = _arrays.numeric(
            result.to_numpy(), series.shape, "after_predict"
        ).copy()
        self._outputs.append(adjusted.reshape(raw.shape))
        encoded = series.to_numpy().copy()
        if self._strategy == "recursive":
            # Avoid numerical round trips for unchanged predictions.
            for row in np.flatnonzero(adjusted != original):
                name = names[row]
                state = self._states[name]
                values = levels(
                    state, adjusted[row : row + 1], self._transformer
                )
                updated[name], target = advance(state, values)
                encoded[row] = target[0]
        self._states.update(updated)
        return pd.Series(encoded, index=series.index, name="prediction")

    def predictions(self) -> np.ndarray:
        """Returns all original-unit forecasts in ID and date order."""
        return np.column_stack(self._outputs).ravel()
