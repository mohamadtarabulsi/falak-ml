# SPDX-License-Identifier: SUL-1.0
"""Validate keyed prediction callbacks and advance transformed forecasts."""

from __future__ import annotations

from collections import abc
from typing import TYPE_CHECKING

import numpy as np

from falak_ml import _arrays
from falak_ml.forecast import (
    _callback_checks,
    _polars_errors,
    _polars_steps,
    _target_power,
    polars_power,
)
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl

    from falak_ml.forecast.polars_targets import Inverse

Callback = abc.Callable[["pl.DataFrame"], "pl.DataFrame"]
_KEYS = ["unique_id", "ds", "origin", "horizon", "model"]


def validate(before: Callback | None, after: Callback | None) -> None:
    """Fail before fitting on non-callable hooks."""
    if before is not None and not callable(before):
        raise TypeError("Expected callable before_predict")
    if after is not None and not callable(after):
        raise TypeError("Expected callable after_predict")


def _apply(
    callback: Callback,
    frame: pl.DataFrame,
    names: tuple[str, ...],
    label: str,
) -> pl.DataFrame:
    """Check the callback result against an independent copy of its keys."""
    engine = _library("polars")
    result = callback(frame.clone())
    if (
        not isinstance(result, engine.DataFrame)
        or result.columns != frame.columns
        or result.select(_KEYS).schema != frame.select(_KEYS).schema
        or not result.select(_KEYS).equals(frame.select(_KEYS))
    ):
        raise _callback_checks.refused(
            f"{label} must preserve keys, row order and columns",
            engine.DataFrame,
            result,
            frame.height,
            frame.columns,
        )
    for name in names:
        field = label if label == "after_predict" else f"{label} {name}"
        _polars_errors.column(
            lambda values, field=field: _arrays.numeric(
                values.to_numpy(), (frame.height,), field
            ),
            result,
            name,
        )
    return result.select(names)


def inputs(
    before: Callback | None, rows: pl.DataFrame, names: tuple[str, ...]
) -> np.ndarray:
    """Expose only the keys and issued estimator features."""
    if before is None:
        return rows.select(names).to_numpy()
    # Stacked regression also uses the immutable horizon as a feature.
    frame = rows.select(*_KEYS, *(name for name in names if name not in _KEYS))
    return _apply(before, frame, names, "before_predict").to_numpy()


class Feedback:
    """Keep a private rolling anchor for each layer of target differences.

    Only a recursive model continues from an edited value. The leads of
    direct and stacked models keep the path that the estimators predicted.
    """

    def __init__(self, inverse: Inverse | None, recursive: bool):
        self.inverse = inverse
        self.recursive = recursive
        self.anchors: list[np.ndarray] = (
            [] if inverse is None else [a.copy() for a in inverse.anchors]
        )

    def _restore(
        self, prediction: np.ndarray, index: int
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        """Undo the target steps, keeping the level at each difference."""
        inverse = self.inverse
        values = prediction
        levels = []
        if inverse is not None:
            anchors = iter(reversed(self.anchors))
            for stage in reversed(inverse.steps):
                if stage == "difference":
                    anchor = next(anchors)
                    values = values + anchor[:, index % anchor.shape[1]]
                    levels.append(values)
                else:
                    values = _polars_steps.undo(
                        stage,
                        values,
                        inverse.stats,
                        inverse.global_transformer,
                    )
        if not np.isfinite(values).all():
            raise ValueError("Inverse transform exceeds numeric range")
        return values, levels

    def apply(
        self,
        after: Callback,
        rows: pl.DataFrame,
        prediction: np.ndarray,
        lead: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Convert to original units, apply the hook and update feedback."""
        engine = _library("polars")
        index = lead - 1
        inverse = self.inverse
        with np.errstate(over="ignore", invalid="ignore"):
            values, levels = self._restore(prediction, index)
            frame = rows.select(_KEYS).with_columns(
                prediction=engine.Series(values)
            )
            result = _apply(after, frame, ("prediction",), "after_predict")
            updated = result["prediction"].to_numpy().astype(float, copy=False)
            if inverse is None:
                return updated, updated
            if not self.recursive:
                for anchor in self.anchors:
                    anchor[:, index % anchor.shape[1]] = levels.pop()
                return updated, prediction
            changed = updated != values
            adjusted = updated[changed]
            anchors = iter(self.anchors)
            selected = inverse.stats.filter(engine.Series(changed))
            for stage in inverse.steps:
                if stage == "difference":
                    anchor = next(anchors)
                    slot = index % anchor.shape[1]
                    # Keep exact intermediate values on unchanged paths.
                    level = levels.pop()
                    level[changed] = adjusted
                    adjusted = adjusted - anchor[changed, slot]
                    anchor[:, slot] = level
                elif not adjusted.size:
                    continue
                elif stage == "global":
                    adjusted = _target_power.column(
                        inverse.global_transformer.transform, adjusted
                    )
                elif stage == "boxcox":
                    adjusted = polars_power.forward(adjusted, selected)
                elif stage == "log1p":
                    if (adjusted <= -1).any():
                        raise ValueError("log1p requires predictions above -1")
                    adjusted = np.log1p(adjusted)
                else:
                    center = selected["center"].to_numpy()
                    spread = selected["spread"].to_numpy()
                    adjusted = (adjusted - center) / spread
            feedback = prediction.astype(float, copy=True)
            feedback[changed] = adjusted
            if not np.isfinite(feedback).all():
                raise ValueError("after_predict exceeds numeric range")
            return updated, feedback
