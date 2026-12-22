# SPDX-License-Identifier: SUL-1.0
"""Apply past-only lag expressions across named components and sample paths."""

from collections import abc
import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _validation, lag_plan
from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast.components import Components
from falak_ml.forecast.lags import _History, _source
from falak_ml.forecast.panel import Panel, _timestamps


@dataclasses.dataclass(frozen=True)
class WindowTransform:
    """Name a lag expression and select the components it applies to.

    Attributes:
        name: Suffix appended to each selected ID after a double underscore.
        transform: Rolling, expanding, exponential or combined lag expression.
        components: Ordered IDs. Defaults to all components.
        lag: Number of rows back to the latest input. An explicit Lag in
            the expression sets its own absolute lag. Offsets apply to both.
    """

    name: str
    transform: lt.Transform
    components: abc.Sequence[str | int] | None = None
    lag: int = 1

    def __post_init__(self) -> None:
        if (
            not isinstance(self.name, str)
            or not self.name.strip()
            or self.name != self.name.strip()
            or not self.name.isprintable()
        ):
            raise ValueError("Expected a nonempty window name")
        if self.components is not None:
            if isinstance(self.components, (str, abc.Mapping, abc.Set)) or not (
                pd.api.types.is_list_like(self.components)
            ):
                raise ValueError("Expected an ordered sequence of components")
            object.__setattr__(self, "components", tuple(self.components))


@dataclasses.dataclass(frozen=True)
class _Recipe:
    """A combination of one or more lagged statistics on the same inputs."""

    source: Components
    labels: tuple[str, ...]
    plan: lag_plan.Plan
    inputs: dict[str, tuple[int, lag_plan.Window]]

    @property
    def start(self):
        """First output index with enough history for every operand."""
        return max(
            age + (spec.minimum - 1) * spec.period
            for age, spec in self.inputs.values()
        )

    def releases(self, start):
        """Keep nanosecond timestamps throughout, even for long histories."""
        times = self.source.available_at
        if times is None:
            return None
        values = times.to_numpy()
        dates = self.source.dates.to_numpy()[start:, None]
        result = np.broadcast_to(dates, values[start:].shape).copy()
        for age, spec in self.inputs.values():
            previous = values[:-age]
            first = start - age
            if spec.width is not None:
                windows = _rolling(
                    previous, first, spec, pd.Timestamp.min.to_datetime64()
                )
                latest = windows.max(axis=-1)
            elif spec.alpha == 1 or spec.period >= len(previous):
                latest = previous[first:]
            else:
                latest = _prefix_max(previous, spec.period)[first:]
            np.maximum(result, latest, out=result)
        return result

    def evaluate(self, start, stop, releases):
        """Compute just the requested prefix and copy the static metadata."""
        values = self.source.to_array()[:stop]
        with np.errstate(over="ignore", invalid="ignore"):
            results = {
                key: _scores(values, start, age, spec)
                for key, (age, spec) in self.inputs.items()
            }
        self.plan.finish(results)
        output = results[self.plan.outputs[0]]
        if not np.isfinite(output).all():
            raise ValueError("Nonfinite window result or zero denominator")
        static = self.source.static
        if static is not None:
            static.index = self.labels
        return Components(
            output,
            dates=self.source.dates[start:stop],
            components=self.labels,
            static=static,
            available_at=None if releases is None else releases[: stop - start],
        )


def _prepare(source, request):
    """Reuse the lag planner's validation and arithmetic ordering."""
    if not isinstance(request, WindowTransform):
        raise ValueError("Expected WindowTransform requests")
    plan = lag_plan.Plan()
    lag = _validation.positive(request.lag, "lag")
    plan.outputs.append(plan.resolve(request.transform, lag))
    point = lag_plan.Window("mean", width=1)
    inputs = {f"lag{age}": (age, point) for age in plan.points}
    for spec, requests in plan.windows.items():
        for key, age in requests.items():
            inputs[key] = age, spec
    if request.components is not None:
        source = source.select(components=request.components)
    labels = tuple(f"{key}__{request.name}" for key in source.components)
    return _Recipe(source, labels, plan, inputs)


def _prefix_max(times, period):
    """Accumulate exact release times separately in each seasonal phase."""
    result = times.copy()
    full = len(times) // period * period
    phases = result[:full].reshape(-1, period, times.shape[1])
    np.maximum.accumulate(phases, axis=0, out=phases)
    if full < len(times):
        tail = result[full:]
        np.maximum(tail, phases[-1, : len(tail)], out=tail)
    return result


def _rolling(values, first, spec, fill):
    """Build a view with a final axis containing only the sampled lags."""
    period = spec.period
    width = min(spec.width, 1 + (len(values) - 1) // period)
    if width == 1:
        return values[first:, ..., None]
    span = (width - 1) * period
    if span > first:
        shape = (span - first, *values.shape[1:])
        values = np.concatenate((np.full(shape, fill, values.dtype), values))
    else:
        values = values[first - span :]
    view = np.lib.stride_tricks.sliding_window_view(values, span + 1, axis=0)
    return view[..., ::period]


def _reduce(windows, statistic):
    """Apply the requested statistic over independent trailing windows."""
    if statistic.startswith("q"):
        return np.nanquantile(windows, float(statistic[1:]), axis=-1)
    if statistic == "std":
        return np.nanstd(windows, axis=-1, ddof=1)
    return getattr(np, "nan" + statistic)(windows, axis=-1)


def _scores(values, start, age, spec):
    """Avoid any rounding dependence on expired, potentially late reports."""
    if spec.width == 1 or spec.alpha == 1:
        return values[start - age : -age]
    if spec.width is None:
        history = _History(
            pd.DataFrame(), values.reshape(len(values), -1).T, None
        )
        scores, _ = _source(history, spec, age)
        result = scores.T.reshape((-1, *values.shape[1:]))
        result = result[start - age :]
    else:
        windows = _rolling(values[:-age], start - age, spec, np.nan)
        # Limit temporary arrays used by quantile and sample deviation.
        batch = max(1, 1_000_000 // windows[0].size)
        result = np.empty(windows.shape[:-1])
        for row in range(0, len(result), batch):
            result[row : row + batch] = _reduce(
                windows[row : row + batch], spec.statistic
            )
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite window statistic, rescale the input")
    return result


def _retain(source, recipes, keep):
    """Preserve the original component order for retained series."""
    if not isinstance(keep, str) or keep not in ("all", "none", "others"):
        raise ValueError("keep must be 'all', 'others' or 'none'")
    if keep == "none":
        return None
    if keep == "all":
        return source
    used = {key for recipe in recipes for key in recipe.source.components}
    remaining = [key for key in source.components if key not in used]
    return source.select(components=remaining) if remaining else None


def _limit(as_of, start, length, releases, retained):
    """End before the first unavailable row, never bridging a release gap."""
    if as_of is None:
        return length
    if releases[0] is None:
        raise ValueError("as_of requires available_at timestamps")
    cutoff = _timestamps(pd.Series([as_of], name="as_of")).iloc[0]
    checks = releases.copy()
    if retained is not None:
        checks.append(retained.available_at.to_numpy()[start:])
    stop = length
    for times in checks:
        late = np.flatnonzero((times >= cutoff.to_datetime64()).any(axis=1))
        if len(late):
            stop = min(stop, start + int(late[0]))
    if stop == start:
        raise ValueError("No complete output prefix published before as_of")
    return stop


def window_transform(
    data: Components | Panel,
    *windows: WindowTransform,
    keep: str = "none",
    as_of: Any = None,
) -> Components:
    """Derive one series per selected component and expression.

    Args:
        data: Dense components or a prepared panel's observed targets.
        *windows: Expressions evaluated independently on the original inputs.
            For successive operations, pass the output into another call.
        keep: Include all originals ("all"), only unselected originals
            ("others"), or derived series alone ("none").
        as_of: Keep the complete prefix released strictly before this UTC
            cutoff. Requires release metadata. Without a cutoff, return
            historical results together with any publication timestamps.

    Returns:
        Components on the common dates left after warmup. Each result uses
        earlier rows of its own path and inherits the source's static data.
        Its publication time is at least the output date and as late as the
        last input released. Retained series keep their original releases.

    Raises:
        ValueError: For invalid inputs, duplicate labels, insufficient history,
            nonfinite outputs, or an empty published prefix.
    """
    if isinstance(data, Panel):
        frame = data.frame[["unique_id", "ds", "y", "available_at"]]
        data = Components.from_frame(frame)
    if not isinstance(data, Components) or not windows:
        raise ValueError("Expected Components or Panel and at least one window")
    recipes = [_prepare(data, window) for window in windows]
    start = max(recipe.start for recipe in recipes)
    if start >= data.shape[0]:
        raise ValueError("Not enough history for the requested windows")
    retained = _retain(data, recipes, keep)
    releases = [recipe.releases(start) for recipe in recipes]
    stop = _limit(as_of, start, data.shape[0], releases, retained)
    items = []
    if retained is not None:
        items.append(
            retained.select(start=data.dates[start], end=data.dates[stop - 1])
        )
    for recipe, times in zip(recipes, releases, strict=True):
        items.append(recipe.evaluate(start, stop, times))
    return Components.concat(items, axis="component")
