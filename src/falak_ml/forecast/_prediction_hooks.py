# SPDX-License-Identifier: SUL-1.0
"""Adapts named prediction callbacks to a fitted numeric estimator."""

from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml import _arrays
from falak_ml.forecast import _global_design as design
from falak_ml.forecast.regression import _checked

Before = abc.Callable[[pd.DataFrame], pd.DataFrame]
After = abc.Callable[[pd.Series], pd.Series]


@dataclasses.dataclass(frozen=True)
class Callbacks:
    """Validates a callback pair before dispatch to prediction workers."""

    before: Before | None = None
    after: After | None = None

    def __post_init__(self) -> None:
        if self.before is not None and not callable(self.before):
            raise TypeError("Expected callable before_predict")
        if self.after is not None and not callable(self.after):
            raise TypeError("Expected callable after_predict")


class Hooks:
    """Runs callbacks per step, retaining exact outputs in original units."""

    def __init__(
        self,
        before: Before | None,
        after: After | None,
        result: pd.DataFrame,
        columns: tuple[str, ...],
        context: design.Context,
        steps: int,
    ) -> None:
        self.callbacks = Callbacks(before, after)
        self.columns = columns
        self.steps = steps
        self.context = context
        if before is not None or after is not None:
            self.index = pd.MultiIndex.from_frame(
                result[["unique_id", "ds", "horizon"]]
            )
        if after is not None:
            self.output = np.empty(len(result))

    def wrap(self, estimator: Any, step: int | None = None) -> Any:
        """Applies hooks only when explicitly requested."""
        if self.callbacks.before is None and self.callbacks.after is None:
            return estimator
        return _Wrapper(self, estimator, step)

    def predict(
        self, estimator: Any, matrix: np.ndarray, step: int | None
    ) -> np.ndarray:
        """Calls hooks on copies and checks their return values."""
        rows = slice(None) if step is None else slice(step, None, self.steps)
        index = self.index[rows]
        if self.callbacks.before is not None:
            frame = self.callbacks.before(
                pd.DataFrame(
                    matrix.copy(),
                    index=index.copy(deep=True),
                    columns=self.columns,
                )
            )
            if (
                not isinstance(frame, pd.DataFrame)
                or not frame.index.identical(index)
                or tuple(frame.columns) != self.columns
            ):
                raise ValueError(
                    "before_predict must preserve index and columns"
                )
            matrix = _arrays.numeric(
                frame.to_numpy(), matrix.shape, "before_predict"
            )
        values = _checked(estimator, matrix)
        if self.callbacks.after is None:
            return values
        repeats = self.steps if step is None else 1
        center = np.repeat(self.context.center, repeats)
        scale = np.repeat(self.context.scale, repeats)
        original = values * scale + center
        if not np.isfinite(original).all():
            raise ValueError("Rescaled predictions must be finite")
        series = self.callbacks.after(
            pd.Series(original, index=index.copy(deep=True), name="prediction")
        )
        if not isinstance(series, pd.Series) or not series.index.identical(
            index
        ):
            raise ValueError("after_predict must preserve index")
        self.output[rows] = _arrays.numeric(
            series.to_numpy(), values.shape, "after_predict"
        )
        return (self.output[rows] - center) / scale


@dataclasses.dataclass(frozen=True)
class _Wrapper:
    """Implements the estimator protocol for one prediction batch."""

    hooks: Hooks
    estimator: Any
    step: int | None

    def predict(self, matrix: np.ndarray) -> np.ndarray:
        """Preserves the estimator's unit convention for recursive feedback."""
        return self.hooks.predict(self.estimator, matrix, self.step)
