# SPDX-License-Identifier: SUL-1.0
"""Column-preserving transforms for local and pooled panel preprocessing."""

from collections import abc
import dataclasses
import numbers
from typing import Any

import numpy as np
import pandas as pd
from scipy import special
from sklearn import base
from sklearn import preprocessing

from falak_ml import _arrays
from falak_ml.forecast import _target_power
from falak_ml.forecast.panel import _RESERVED, _numbers, _series_ids


class _BoxCox:
    """Fits an independent power to each column, with optional fixed power."""

    def __init__(self, power: float | None):
        self.power = power
        self.states = []

    def fit(self, values: np.ndarray) -> None:
        """Estimates powers and measurement units on training data."""
        if self.power is None:
            self.states = [
                _target_power.box_cox(column)[1] for column in values.T
            ]
        else:
            state = _target_power.Power(float(self.power), 1.0)
            self.states = [state] * values.shape[1]

    def transform(self, values: np.ndarray) -> np.ndarray:
        """Converts positive measurements to the fitted scale."""
        if (values <= 0).any():
            raise ValueError("Box-Cox requires positive values")
        return np.column_stack(
            [
                special.boxcox(column / state.unit, state.exponent)
                for column, state in zip(values.T, self.states, strict=True)
            ]
        )

    def inverse_transform(self, values: np.ndarray) -> np.ndarray:
        """Restores each column on its original scale."""
        return np.column_stack(
            [
                state.restore(column)
                for column, state in zip(values.T, self.states, strict=True)
            ]
        )


_BUILTINS = {
    "standard": preprocessing.StandardScaler,
    "robust": preprocessing.RobustScaler,
    "minmax": preprocessing.MinMaxScaler,
    "boxcox": _BoxCox,
}


def _valid_column(name: Any) -> bool:
    """Accepts the target or a covariate, never a key or a clock."""
    return (
        isinstance(name, str)
        and bool(name.strip())
        and (name not in _RESERVED or name == "y")
        and not name.endswith("_at")
    )


def _check_columns(columns: Any) -> None:
    if (
        isinstance(columns, str)
        or not isinstance(columns, abc.Sequence)
        or not columns
        or not all(_valid_column(name) for name in columns)
        or len(set(columns)) != len(columns)
    ):
        raise ValueError("Expected distinct target or covariate columns")


def _check_template(template: Any, invertible: bool) -> None:
    """Finds the methods that the pipeline will call on a transformer."""
    if isinstance(template, str):
        if template not in _BUILTINS:
            raise ValueError(f"Unknown panel transform {template!r}")
        return
    methods = ["fit", "transform"]
    if invertible:
        methods.append("inverse_transform")
    if not all(callable(getattr(template, key, None)) for key in methods):
        raise ValueError(f"Expected a transformer with {methods}")


@dataclasses.dataclass(frozen=True)
class PanelStep:
    """One transformation in a PanelPipeline.

    Attributes:
        transformer: 'standard', 'robust', 'minmax', 'boxcox' or a cloneable
            scikit-learn transformer that preserves rows and column count.
            A target transform must expose inverse_transform.
        columns: Either ('y',) or distinct numeric covariates to fit jointly.
        global_fit: Use one shared transformer instead of one per series.
        power: Fixed Box-Cox exponent, or None to estimate it from history.
    """

    transformer: Any
    _: dataclasses.KW_ONLY
    columns: tuple[str, ...] = ("y",)
    global_fit: bool = False
    power: float | None = None

    def __post_init__(self) -> None:
        _check_columns(self.columns)
        object.__setattr__(self, "columns", tuple(self.columns))
        if "y" in self.columns and len(self.columns) != 1:
            raise ValueError("Use separate steps for y and covariates")
        if not isinstance(self.global_fit, bool):
            raise ValueError("global_fit must be a boolean")
        _check_template(self.transformer, "y" in self.columns)
        if self.power is not None and (
            not isinstance(self.transformer, str)
            or self.transformer != "boxcox"
            or isinstance(self.power, bool)
            or not isinstance(self.power, numbers.Real)
            or not np.isfinite(float(self.power))
        ):
            raise ValueError("power requires a finite Box-Cox exponent")

    def build(self) -> Any:
        """Constructs an independent, unfitted transformer."""
        if not isinstance(self.transformer, str):
            return base.clone(self.transformer)
        if self.transformer == "boxcox":
            return _BoxCox(self.power)
        return _BUILTINS[self.transformer]()


def _groups(frame: pd.DataFrame, shared: bool) -> dict:
    ids = _series_ids(frame)
    if shared or isinstance(ids, str):
        return {None if shared else ids: slice(None)}
    return ids.groupby(ids, sort=False).indices


@dataclasses.dataclass
class Stage:
    """Owns the independent fitted states for one pipeline step."""

    step: PanelStep
    models: dict[str | None, Any] = dataclasses.field(default_factory=dict)

    def _convert(
        self, key: str | None, block: np.ndarray, method: str, columns
    ) -> np.ndarray:
        """Runs a fitted transformer on the rows of one group."""
        if key not in self.models:
            raise ValueError(f"No local fit for unique_id {key!r}")
        transform = getattr(self.models[key], method, None)
        if not callable(transform):
            raise ValueError(f"No {method} for {columns}")
        return _arrays.numeric(
            transform(block.copy()), block.shape, "transform output"
        )

    def apply(
        self,
        frame: pd.DataFrame,
        *,
        fit: bool = False,
        inverse: bool = False,
        prediction: str | None = None,
    ) -> None:
        """Applies a step in place on a private frame, by row position."""
        columns = self.step.columns if prediction is None else (prediction,)
        if missing := set(columns).difference(frame.columns):
            raise ValueError(f"Missing transform columns {sorted(missing)}")
        values = np.column_stack(
            [_numbers(frame[name]).to_numpy() for name in columns]
        )
        if not np.isfinite(values).all():
            raise ValueError("Expected complete numeric transform inputs")
        result = np.empty_like(values)
        method = "inverse_transform" if inverse else "transform"
        for key, indices in _groups(frame, self.step.global_fit).items():
            block = values[indices]
            try:
                with np.errstate(invalid="raise", over="raise", divide="raise"):
                    if fit:
                        self.models[key] = self.step.build()
                        self.models[key].fit(block.copy())
                    result[indices] = self._convert(key, block, method, columns)
                    if fit and columns == ("y",):
                        _target_power.check_inverse(
                            self.models[key], result[indices], block[:, 0]
                        )
            except FloatingPointError as error:
                raise ValueError("Nonfinite panel transformation") from error
        for name, column in zip(columns, result.T, strict=True):
            frame[name] = column
