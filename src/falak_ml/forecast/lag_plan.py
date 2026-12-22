# SPDX-License-Identifier: SUL-1.0
"""Validate and group shared lag expressions before scanning the panel."""

from collections import abc
import dataclasses
import numbers
import operator
import re

import numpy as np

from falak_ml.forecast import _validation
from falak_ml.forecast import lag_transforms as lt

_ARITHMETIC = (
    operator.add,
    operator.sub,
    operator.mul,
    operator.truediv,
    np.add,
    np.subtract,
    np.multiply,
    np.divide,
    np.minimum,
    np.maximum,
)


@dataclasses.dataclass(frozen=True)
class Window:
    """Identify a shared calculation independent of the output lag."""

    statistic: str
    period: int = 1
    width: int | None = None
    minimum: int = 1
    alpha: float | None = None


def _rolling(
    transform: lt.Transform, stat: str, period: int, name: str, pooled: bool
) -> tuple[str, Window]:
    """Check a trailing window and the threshold for an early estimate.

    A window over the readings of several series can hold more than one
    reading per date. Its threshold may then exceed its width in dates.
    """
    width = _validation.positive(transform.window_size, "window_size")
    minimum = width
    name += f"_window_size{width}"
    if transform.min_samples is not None:
        minimum = _validation.positive(transform.min_samples, "min_samples")
        if minimum > width and not pooled:
            raise ValueError("min_samples cannot exceed window_size")
        name += f"_min_samples{minimum}"
    if stat == "std":
        if width < 2 and not pooled:
            raise ValueError("Sample standard deviation needs two observations")
        minimum = max(2, minimum)
    return name, Window(stat, period, width, minimum)


def _window(
    transform: lt.Transform, lag: int, pooled: bool
) -> tuple[str, Window]:
    """Use MLForecast's column convention for local statistics."""
    kind = type(transform).__name__
    if getattr(lt, kind, None) is not type(transform):
        raise ValueError("Expected a Falak lag transform")
    prefix = re.sub(r"(?<!^)(?=[A-Z])", "_", kind).lower()
    name = f"{prefix}_lag{lag}"
    if isinstance(transform, lt.ExponentiallyWeightedMean):
        alpha = transform.alpha
        if (
            not isinstance(alpha, numbers.Real)
            or isinstance(alpha, (bool, np.timedelta64))
            or not 0 < alpha <= 1
            or not 0 < float(alpha) <= 1
        ):
            raise ValueError("alpha must be a smoothing factor in (0, 1]")
        return f"{name}_alpha{float(alpha)}", Window("mean", alpha=float(alpha))
    stat = prefix.split("_")[-1]
    if stat == "quantile":
        probability = float(_validation.levels([transform.p])[0])
        name += f"_p{probability}"
        stat = f"q{probability}"
    elif stat not in ("mean", "std", "min", "max", "sum"):
        raise ValueError("Expected a Falak lag transform")
    period = 1
    if prefix.startswith("seasonal_"):
        period = _validation.positive(transform.season_length, "season_length")
        name += f"_season_length{period}"
    if "rolling" in prefix:
        return _rolling(transform, stat, period, name, pooled)
    return name, Window(stat, period, minimum=2 if stat == "std" else 1)


@dataclasses.dataclass(frozen=True)
class _Operation:
    """Combine two available inputs without allowing a cross-row callback."""

    left: str
    right: str
    function: abc.Callable

    def evaluate(self, features: dict[str, np.ndarray]) -> np.ndarray:
        """Zero denominators are undefined, numeric overflow is an error."""
        left = features[self.left]
        right = features[self.right]
        if self.function in (operator.truediv, np.divide):
            right = np.where(right == 0, np.nan, right)
        with np.errstate(over="ignore", invalid="ignore"):
            values = self.function(left, right)
        if np.isinf(values).any():
            raise ValueError("Nonfinite lag feature, rescale the input")
        return values


@dataclasses.dataclass
class Plan:
    """Group shared windows and evaluate combinations in dependency order."""

    points: set[int] = dataclasses.field(default_factory=set)
    windows: dict[Window, dict[str, int]] = dataclasses.field(
        default_factory=dict
    )
    operations: dict[str, _Operation] = dataclasses.field(default_factory=dict)
    outputs: list[str] = dataclasses.field(default_factory=list)
    pooled: bool = False

    def resolve(
        self, transform: lt.Transform, base: int, offset: int = 0
    ) -> str:
        """Accumulate signed offsets before looking up a shared source."""
        if isinstance(transform, lt.Offset):
            n = transform.n
            if not isinstance(n, (int, np.integer)) or isinstance(
                n, (bool, np.timedelta64)
            ):
                raise ValueError("Offset requires an integer n")
            return self.resolve(transform.tfm, base, offset + int(n))
        if isinstance(transform, lt.Combine):
            function = transform.operator
            if not any(function is item for item in _ARITHMETIC):
                raise ValueError("Combine requires a supported binary operator")
            left = self.resolve(transform.tfm1, base, offset)
            right = self.resolve(transform.tfm2, base, offset)
            # Parentheses distinguish (a - b) - c from a - (b - c).
            first = f"({left})" if left in self.operations else left
            second = f"({right})" if right in self.operations else right
            name = f"{first}_{function.__name__}_{second}"
            operation = _Operation(left, right, function)
            if self.operations.setdefault(name, operation) != operation:
                raise ValueError(f"Ambiguous lag feature {name}")
            return name
        if isinstance(transform, lt.Lag):
            point = _validation.positive(transform.lag, "lag")
            age = _validation.positive(point + offset, "effective lag")
            self.points.add(age)
            return f"lag{age}"
        age = _validation.positive(base + offset, "effective lag")
        name, spec = _window(transform, age, self.pooled)
        self.windows.setdefault(spec, {})[name] = age
        return name

    def reach(self) -> int | None:
        """Counts the past dates the features read, or None for all dates."""
        ages = [*self.points]
        for spec, requests in self.windows.items():
            if spec.width is None:
                return None
            ages.append(max(requests.values()) + (spec.width - 1) * spec.period)
        return max(ages)

    def finish(self, columns: dict[str, np.ndarray]) -> None:
        """Keep only explicitly requested columns, in the caller's order."""
        for name, operation in self.operations.items():
            columns[name] = operation.evaluate(columns)
        selected = {name: columns.pop(name) for name in self.outputs}
        for name in self.operations:
            columns.pop(name, None)
        for group in self.windows.values():
            for name in group:
                columns.pop(name, None)
        for age in self.points:
            columns.pop(f"lag{age}", None)
        columns.update(selected)


def prepare(
    requests: lt.Requests | None,
    lags: tuple[int, ...],
    *,
    factory: type[Plan] = Plan,
    pooled: bool = False,
) -> Plan:
    """Check the requests and reject any duplicate user-visible columns.

    Set pooled if windows cover the single readings of several series.
    """
    plan = factory(pooled=pooled)
    if requests is None:
        return plan
    if not isinstance(requests, abc.Mapping) or not requests:
        raise ValueError("lag_transforms requires a nonempty mapping")
    seen = {f"lag{lag}" for lag in lags}
    for key, expressions in requests.items():
        lag = _validation.positive(key, "lag_transforms key")
        if not isinstance(expressions, abc.Sequence) or not expressions:
            raise ValueError("Expected a nonempty sequence of lag transforms")
        for expression in expressions:
            name = plan.resolve(expression, lag)
            if name in seen:
                raise ValueError(f"Duplicate lag feature {name}")
            seen.add(name)
            plan.outputs.append(name)
    plan.points.difference_update(lags)
    return plan
