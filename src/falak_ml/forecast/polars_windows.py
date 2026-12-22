# SPDX-License-Identifier: SUL-1.0
"""Apply scalar functions to complete, released Polars lag windows."""

from __future__ import annotations

from collections import abc
import dataclasses
import math
import numbers
import re
from typing import TYPE_CHECKING

import numpy as np

from falak_ml.forecast import _validation, lag_plan
from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl


@dataclasses.dataclass(frozen=True)
class PolarsWindow(lt.Transform):
    """Compute one feature from a fixed number of published observations.

    Use directly in lag_transforms or group_lag_transforms. The mapping key
    specifies the age of the newest observation. Supply a pure, deterministic
    function that returns one finite number for a tuple ordered oldest first.
    Models with custom functions are saved as Python objects.

    Attributes:
        name: Identifier for the output column, suffixed with _lag and age.
        window_size: Number of observations required for one evaluation.
        function: Callable accepting one immutable tuple of values.
        period: Distance in time steps between consecutive window entries.
    """

    name: str
    window_size: int
    function: abc.Callable[[tuple[float, ...]], float]
    period: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not re.fullmatch(
            r"[a-zA-Z][a-zA-Z0-9_]*", self.name
        ):
            raise ValueError(
                "Use a feature name like 'spread' or 'max_drawdown'"
            )
        _validation.positive(self.window_size, "window_size")
        _validation.positive(self.period, "period")
        if not callable(self.function):
            raise ValueError("PolarsWindow requires a callable function")

    def apply(self, window: tuple[float, ...]) -> float:
        """Reject invalid scalars before constructing the estimator input."""
        value = self.function(window)
        if isinstance(value, numbers.Real) and not isinstance(
            value, (bool, np.timedelta64)
        ):
            try:
                result = float(value)
            except OverflowError:
                result = math.inf
            if math.isfinite(result):
                return result
        raise ValueError(f"{self.name} must return one finite real number")


@dataclasses.dataclass(frozen=True)
class Request:
    """Identify a callback by its name and effective lag."""

    window: PolarsWindow
    lag: int

    @property
    def name(self) -> str:
        """Identify this feature independently of the function's name."""
        return f"{self.window.name}_lag{self.lag}"

    @property
    def span(self) -> int:
        """Return the age of the oldest window entry."""
        return self.lag + (int(self.window.window_size) - 1) * int(
            self.window.period
        )

    def evaluate(self, frame: pl.DataFrame) -> pl.Series:
        """Scan one series at a time without materializing a lag matrix."""
        engine = _library("polars")
        result = np.full(frame.height, np.nan)
        span = self.span
        if span < frame.height:
            # Both series and pooled histories arrive sorted by key and step
            # on a complete grid, including one empty forecasting slot.
            key = engine.col("unique_id")
            valid = frame.select(key == key.shift(span)).to_series()
            releases = frame["release"].to_list()
            values = frame["y"].to_list()
            steps = frame["step"].to_list()
            for index in valid.arg_true():
                positions = slice(
                    index - span, index - self.lag + 1, int(self.window.period)
                )
                if any(
                    stamp is None or stamp > steps[index]
                    for stamp in releases[positions]
                ):
                    continue
                window = tuple(values[positions])
                if None not in window:
                    result[index] = self.window.apply(window)
        return engine.Series(self.name, result, nan_to_null=True)


@dataclasses.dataclass
class _WindowPlan(lag_plan.Plan):
    """Resolve callback leaves alongside native lag expressions."""

    callbacks: dict[str, Request] = dataclasses.field(default_factory=dict)

    def resolve(
        self, transform: lt.Transform, base: int, offset: int = 0
    ) -> str:
        """Evaluate each distinct callback once per window, even if reused."""
        if not isinstance(transform, PolarsWindow):
            return super().resolve(transform, base, offset)
        age = _validation.positive(base + offset, "effective lag")
        request = Request(transform, age)
        previous = self.callbacks.setdefault(request.name, request).window
        if (
            previous.function is not transform.function
            or previous.window_size != transform.window_size
            or previous.period != transform.period
        ):
            raise ValueError(f"Conflicting definitions of {request.name}")
        return request.name


def prepare(
    requests: lt.Requests | None, lags: tuple[int, ...], pooled: bool = False
) -> tuple[lag_plan.Plan, tuple[Request, ...]]:
    """Reject aliases of intermediate results before computing any values."""
    plan = lag_plan.prepare(requests, lags, factory=_WindowPlan, pooled=pooled)
    reserved = set(plan.operations)
    for group in plan.windows.values():
        reserved.update(group)
    for name in plan.callbacks:
        if name in reserved:
            raise ValueError(f"Ambiguous lag feature {name}")
    return plan, tuple(plan.callbacks.values())
