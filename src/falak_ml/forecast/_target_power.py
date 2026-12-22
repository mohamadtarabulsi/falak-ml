# SPDX-License-Identifier: SUL-1.0
"""Local power transformations and global target preprocessing."""

import dataclasses
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize
from scipy import special
from sklearn import base

from falak_ml import _arrays


@dataclasses.dataclass(frozen=True)
class Power:
    """Captures the fitted Box-Cox power and local unit of measurement."""

    exponent: float
    unit: float

    def restore(self, values: np.ndarray) -> np.ndarray:
        """Rejects extrapolations outside the inverse transform's domain."""
        levels = special.inv_boxcox(values, self.exponent) * self.unit
        if not np.isfinite(levels).all() or np.any(levels <= 0):
            raise ValueError("Prediction outside the Box-Cox inverse domain")
        return levels


def box_cox(values: np.ndarray) -> tuple[np.ndarray, Power]:
    """Fits a bounded power by maximizing the Gaussian profile likelihood."""
    if np.any(values <= 0):
        raise ValueError("Box-Cox requires positive targets")
    if np.ptp(values) == 0:
        return np.zeros_like(values), Power(1.0, values[0])
    # A geometric mean of one cancels the log-Jacobian term. The negative
    # profile likelihood increases monotonically with transformed variance.
    unit = np.exp(np.log(values).mean())
    normalized = values / unit

    def variance(exponent):
        return np.var(special.boxcox(normalized, exponent))

    optimum = optimize.minimize_scalar(
        variance, bounds=(-2, 2), method="bounded"
    )
    if not optimum.success:
        raise ValueError("Box-Cox estimation failed")
    power = Power(optimum.x, unit)
    result = special.boxcox(normalized, power.exponent)
    if not np.allclose(power.restore(result), values, rtol=1e-6, atol=0):
        raise ValueError("Box-Cox loses precision for this target range")
    return result, power


def check_scale(scale: object) -> None:
    """Accepts a switch or the name of a location and spread rule."""
    if not isinstance(scale, bool) and (
        not isinstance(scale, str)
        or scale not in {"standard", "robust", "minmax"}
    ):
        raise ValueError("Unknown scale")


def invertible(step: object) -> bool:
    """Reports whether a step can be cloned, fitted, applied and undone."""
    return all(
        callable(getattr(step, name, None))
        for name in ("fit", "transform", "inverse_transform", "get_params")
    )


def column(transform, values: np.ndarray) -> np.ndarray:
    """Checks a transformer returns one real value per observation."""
    array = values.reshape(-1, 1).copy()
    return _arrays.numeric(transform(array), array.shape, "target transform")[
        :, 0
    ]


def fit_global(template: Any, frame: pd.DataFrame) -> tuple[pd.DataFrame, Any]:
    """Fits an isolated scikit-learn transformer on one origin's targets."""
    if template is None:
        return frame, None
    transformer = base.clone(template)
    values = frame["y"].to_numpy(dtype=float)
    transformer.fit(values.reshape(-1, 1).copy())
    return frame.assign(y=column(transformer.transform, values)), transformer
