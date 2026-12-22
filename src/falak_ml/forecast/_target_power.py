# SPDX-License-Identifier: SUL-1.0
"""Local power transformations and global target preprocessing."""

from collections import abc
import contextlib
import dataclasses
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize
from scipy import special
from sklearn import base

from falak_ml import _arrays

SCALES = ("standard", "robust", "minmax", "mean_abs")
# QuantileTransformer learns from at most 10,000 rows by default and cuts off
# the few values beyond them, which leaves the unit intact.
_MOST_CUT = 0.01


@contextlib.contextmanager
def naming(series: object) -> abc.Iterator[None]:
    """Adds the series to an error raised while transforming its targets."""
    try:
        yield
    except ValueError as error:
        raise ValueError(f"{error}. Affected series: {series!r}") from error


@dataclasses.dataclass(frozen=True)
class Power:
    """Captures the fitted Box-Cox power and local unit of measurement."""

    exponent: float
    unit: float

    def restore(self, values: np.ndarray) -> np.ndarray:
        """Returns the values on their original scale."""
        return restore(values, self.exponent, self.unit)


def restore(values: np.ndarray, exponent: Any, unit: Any) -> np.ndarray:
    """Undoes a power. Forecasts below its range become zero, their limit."""
    scaled = exponent * values
    with np.errstate(all="ignore"):
        levels = special.inv_boxcox(values, exponent) * unit
    levels = np.where(np.greater(exponent, 0) & (scaled <= -1), 0.0, levels)
    if not np.isfinite(levels).all():
        raise ValueError("Prediction outside the Box-Cox inverse domain")
    return levels


def check(levels: np.ndarray, values: np.ndarray, unit: Any) -> None:
    """Rejects a power that can't give the targets back."""
    # Values far below the typical one may lose digits that do not matter.
    if not (np.abs(levels - values) <= 1e-6 * np.maximum(values, unit)).all():
        raise ValueError("Box-Cox loses precision for this target range")


def box_cox(values: np.ndarray) -> tuple[np.ndarray, Power]:
    """Fits a bounded power by maximizing the Gaussian profile likelihood."""
    if np.any(values <= 0):
        raise ValueError(
            f"Box-Cox requires positive targets, found {values.min():g}"
        )
    if np.ptp(values) == 0:
        return np.zeros_like(values), Power(1.0, values[0])
    # A geometric mean of one cancels the log-Jacobian term. The negative
    # profile likelihood increases monotonically with transformed variance.
    unit = np.exp(np.log(values).mean())
    normalized = values / unit

    def variance(exponent):
        return np.var(special.boxcox(normalized, exponent))

    # A negative power has a largest value, which a forecast can exceed.
    optimum = optimize.minimize_scalar(
        variance, bounds=(0, 2), method="bounded"
    )
    if not optimum.success:
        raise ValueError("Box-Cox estimation failed")
    power = Power(optimum.x, unit)
    result = special.boxcox(normalized, power.exponent)
    check(power.restore(result), values, unit)
    return result, power


def check_scale(scale: object) -> None:
    """Accepts a switch or the name of a location and spread rule."""
    if not isinstance(scale, bool) and scale not in SCALES:
        names = ", ".join(SCALES)
        raise ValueError(
            f"Unknown scale {scale!r}. Choose True, False or one of {names}"
        )


def lacks(step: object) -> list[str]:
    """Lists the methods that a step needs and doesn't have."""
    names = ("fit", "transform", "inverse_transform", "get_params")
    return [name for name in names if not callable(getattr(step, name, None))]


def invertible(step: object) -> bool:
    """Reports whether a step can be cloned, fitted, applied and undone."""
    return not lacks(step)


def column(transform, values: np.ndarray) -> np.ndarray:
    """Checks a transformer returns one real value per observation."""
    array = values.reshape(-1, 1).copy()
    return _arrays.numeric(transform(array), array.shape, "target transform")[
        :, 0
    ]


def check_inverse(
    transformer: Any, encoded: np.ndarray, values: np.ndarray
) -> None:
    """Refuses a transformer that cannot return its own training targets.

    Forecasts would otherwise come back in the wrong units without notice.
    """
    restored = column(transformer.inverse_transform, encoded)
    # Relative to the largest target, so that small units are checked too.
    limit = 1e-9 * np.abs(values).max()
    wrong = ~np.isclose(restored, values, rtol=1e-6, atol=limit)
    if wrong.mean() > _MOST_CUT:
        raise ValueError(
            f"{type(transformer).__name__} cannot invert its own output. "
            "inverse_transform must return the targets given to transform"
        )


def fit_checked(template: Any, values: np.ndarray) -> tuple[Any, np.ndarray]:
    """Fits a copy to one column and checks that it can be undone."""
    transformer = base.clone(template)
    try:
        transformer.fit(values.reshape(-1, 1).copy())
        encoded = column(transformer.transform, values)
        check_inverse(transformer, encoded, values)
    except FloatingPointError as error:
        raise ValueError(
            f"{type(transformer).__name__} exceeds the numeric range for "
            f"targets from {values.min():.6g} to {values.max():.6g}"
        ) from error
    return transformer, encoded


def fit_global(template: Any, frame: pd.DataFrame) -> tuple[pd.DataFrame, Any]:
    """Fits an isolated scikit-learn transformer on one origin's targets."""
    if template is None:
        return frame, None
    values = frame["y"].to_numpy(dtype=float)
    transformer, encoded = fit_checked(template, values)
    return frame.assign(y=encoded), transformer
