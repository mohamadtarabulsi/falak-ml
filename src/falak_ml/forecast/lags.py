# SPDX-License-Identifier: SUL-1.0
"""Compute publication-aware features using vectorized panel operations."""

from collections import abc
from concurrent import futures
import dataclasses
import functools
import importlib
import os
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import scipy

from falak_ml.forecast._lag_scans import scan
from falak_ml.forecast import _lag_panel, _validation
from falak_ml.forecast import columnar_spec, lag_plan, panel
from falak_ml.forecast import lag_transforms as lt
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.step_index import _accept_steps

if TYPE_CHECKING:
    from falak_ml.forecast._grouped_design import LagGroup


@dataclasses.dataclass(frozen=True)
class _History:
    """Dense matrix and first eligible position of each delayed observation."""

    keys: pd.DataFrame
    values: np.ndarray
    release: np.ndarray | None

    def lag(self, offset: int) -> dict[str, np.ndarray]:
        """Shift each row of the panel without crossing series boundaries."""
        result = np.full_like(self.values, np.nan)
        size = result.shape[1]
        if offset < size:
            inputs = self.values[:, :-offset]
            if self.release is not None:
                ready = self.release[:, : size - offset] <= np.arange(
                    offset, size
                )
                inputs = np.where(ready, inputs, np.nan)
            result[:, offset:] = inputs
        return {f"lag{offset}": result.ravel()}

    def rolling(
        self, window: columnar_spec.Window, statistics: tuple[str, ...]
    ) -> dict[str, np.ndarray]:
        """Calculate statistics independently within each seasonal phase."""
        result = {
            window.name(stat): np.full_like(self.values, np.nan).ravel()
            for stat in statistics
        }
        size = self.values.shape[1]
        if window.span >= size:
            return result
        count = size - window.offset * window.period
        values = self.values[:, :count]
        ready = None
        if self.release is not None:
            release = self.release[:, :count]
            limit = np.arange(count) + window.span
            # Exclude labels that would leave the window before publication.
            # Even roundoff in the running sum must not reveal these values.
            values = np.where(release > limit, 0.0, values)
            deadlines = scan(
                _rows(release, window.period), window.length, "max"
            )
            latest = _restore(deadlines, release.shape)
            ready = latest[:, window.span - size :] <= np.arange(
                window.span, size
            )
        grouped = _rows(values, window.period)
        for stat in statistics:
            scores = _restore(scan(grouped, window.length, stat), values.shape)
            tail = scores[:, window.span - size :]
            result[window.name(stat)].reshape(self.values.shape)[
                :, window.span :
            ] = _visible(tail, ready)
        return result

    def cumulative(self, spec: columnar_spec.Features) -> dict[str, np.ndarray]:
        """Use the full prefix only when all its observations are available."""
        result = {}
        size = self.values.shape[1]
        count = max(0, size - spec.offset)
        ready = None
        if self.release is not None and count:
            latest = np.maximum.accumulate(self.release[:, :count], axis=1)
            ready = latest <= np.arange(spec.offset, size)
        values = self.values[:, :count]
        for stat in spec.prefix:
            feature = np.full_like(self.values, np.nan)
            start = int(stat == "std")
            if count > start:
                scores = scan(values, None, stat)
                valid = None if ready is None else ready[:, start:]
                feature[:, spec.offset + start :] = _visible(
                    scores[:, start:], valid
                )
            result[f"expanding_{stat}"] = feature.ravel()
        if spec.ewm is not None:
            smooth = np.full_like(self.values, np.nan)
            if count:
                scores = _ewm(values, float(spec.ewm))
                smooth[:, spec.offset :] = _visible(scores, ready)
            result["ewm_mean"] = smooth.ravel()
        return result


def _ewm(values: np.ndarray, alpha: float) -> np.ndarray:
    """Apply one causal first-order filter per series, seeded by its first y."""
    if alpha == 1 or values.shape[1] == 1:
        return values
    result = np.empty_like(values)
    result[:, 0] = values[:, 0]
    # Match pandas' conversion to and from the center of mass. A one-ulp
    # difference in the weight can be amplified by cancellation.
    weight = 1.0 / (1.0 + (1.0 - alpha) / alpha)
    decay = 1.0 - weight
    # SciPy loads this part on its first use. Few models need it.
    result[:, 1:], _ = scipy.signal.lfilter(
        [weight], [1.0, -decay], values[:, 1:], axis=1, zi=decay * values[:, :1]
    )
    # Pandas leaves the state unchanged when it already equals the input.
    # Repeat only affected series when weighting would round away from it.
    equal = result[:, :-1] == values[:, 1:]
    drift = (equal & (result[:, 1:] != values[:, 1:])).any(axis=1)
    if drift.any():
        smooth = pd.DataFrame(values[drift].T).ewm(alpha=alpha, adjust=False)
        result[drift] = smooth.mean().to_numpy().T
    return result


def _source(
    history: _History, spec: lag_plan.Window, age: int
) -> tuple[np.ndarray, np.ndarray | None]:
    """Calculate the source statistic and its latest publication position."""
    count = history.values.shape[1] - age
    values = history.values[:, :count]
    release = None if history.release is None else history.release[:, :count]
    if spec.period >= count or spec.width == 1:
        return values, release

    latest = None
    if release is not None:
        if spec.width is not None:
            # An expired, unreleased input must not affect later rounding.
            span = min(count, (spec.width - 1) * spec.period)
            limit = np.arange(count) + age + span
            values = np.where(release > limit, 0.0, values)
        latest = _restore(
            scan(_rows(release, spec.period), spec.width, "max"),
            release.shape,
        )
    if spec.alpha is not None:
        scores = _ewm(values, spec.alpha)
    else:
        scores = scan(_rows(values, spec.period), spec.width, spec.statistic)
    return _restore(scores, values.shape), latest


def _transform(
    history: _History, spec: lag_plan.Window, requested: dict[str, int]
) -> dict[str, np.ndarray]:
    """Share a scan across offsets, preserving each offset's release checks."""
    size = history.values.shape[1]
    first = (spec.minimum - 1) * spec.period
    result = {}
    scores = latest = None
    # Delayed rolling windows may exclude different never-usable labels at
    # different ages. Their scans must remain independent.
    independent = history.release is not None and spec.width is not None
    previous = None
    for name, age in sorted(requested.items(), key=lambda item: item[1]):
        feature = np.full_like(history.values, np.nan)
        result[name] = feature.ravel()
        if first + age >= size:
            continue
        if scores is None or (independent and age != previous):
            scores, latest = _source(history, spec, age)
            previous = age
        selected = slice(first, size - age)
        ready = None
        if latest is not None:
            ready = latest[:, selected] <= np.arange(first + age, size)
        feature[:, first + age :] = _visible(scores[:, selected], ready)
    return result


def _rows(values: np.ndarray, period: int) -> np.ndarray:
    """Place each series and seasonal phase in an independent row."""
    if period == 1:
        return values
    missing = -values.shape[1] % period
    padded = np.pad(values, ((0, 0), (0, missing))) if missing else values
    return (
        padded.reshape(len(values), -1, period)
        .transpose(0, 2, 1)
        .reshape(len(values) * period, -1)
    )


def _restore(values: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Restore chronological order and remove any padding."""
    rows = values.reshape(shape[0], -1, values.shape[1]).swapaxes(1, 2)
    return rows.reshape(shape[0], -1)[:, : shape[1]]


def _visible(values: np.ndarray, ready: np.ndarray | None) -> np.ndarray:
    """Mask unavailable windows and reject overflow in usable results."""
    if ready is None:
        valid = np.isfinite(values).all()
    else:
        valid = np.isfinite(values[ready]).all()
        values = np.where(ready, values, np.nan)
    if not valid:
        raise ValueError("Nonfinite lag feature, rescale the input")
    return values


def _history(batch: panel.Panel, dates: pd.DatetimeIndex) -> _History:
    """Keep only earlier labels and append one slot for the prediction."""
    frame = batch.frame
    ids = frame["unique_id"].to_numpy()[:: len(batch.dates)]
    shape = (len(ids), len(batch.dates))
    size = len(dates)
    values = np.zeros((len(ids), size))
    values[:, :-1] = frame["y"].to_numpy().reshape(shape)[:, : size - 1]
    times = frame["available_at"].to_numpy().reshape(shape)[:, : size - 1]
    release = None
    if (times >= dates.to_numpy()[1:]).any():
        # Searching integer positions preserves nanosecond cutoff equality
        # when a rolling maximum later operates in float64.
        release = np.searchsorted(dates.to_numpy(), times, side="right")
        values[:, :-1][release == size] = 0.0
    keys = pd.DataFrame(
        {
            "unique_id": np.repeat(ids, size),
            "ds": np.tile(dates.to_numpy(), len(ids)),
        },
        copy=False,
    )
    return _History(keys, values, release)


def _run(
    tasks: list[abc.Callable[[], dict[str, np.ndarray]]], threads: int
) -> dict[str, np.ndarray]:
    """Collect the arrays of independent calculations in request order."""
    columns = {}
    workers = min(threads, len(tasks), os.cpu_count() or 1)
    if workers <= 1:
        for task in tasks:
            columns.update(task())
    else:
        with futures.ThreadPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(task) for task in tasks]
            for job in jobs:
                columns.update(job.result())
    return columns


def _features(
    history: _History,
    spec: columnar_spec.Features,
    plan: lag_plan.Plan,
    threads: int,
) -> dict[str, np.ndarray]:
    """Calculate every requested column for one rectangle of histories."""
    tasks = [functools.partial(history.lag, lag) for lag in spec.lags]
    tasks.extend(
        functools.partial(history.rolling, window, spec.fixed)
        for window in spec.windows
    )
    if spec.prefix or spec.ewm is not None:
        tasks.append(functools.partial(history.cumulative, spec))
    tasks.extend(functools.partial(history.lag, lag) for lag in plan.points)
    tasks.extend(
        functools.partial(_transform, history, window, requests)
        for window, requests in plan.windows.items()
    )
    columns = _run(tasks, threads)
    plan.finish(columns)
    return columns


def _staggered(
    batches: list[tuple[panel.Panel, pd.DatetimeIndex]],
    features: abc.Callable[[_History], dict[str, np.ndarray]],
) -> pd.DataFrame:
    """Calculate each block of similar lengths, then drop its padding."""
    tables = []
    for batch, dates in batches:
        for block in _lag_panel.blocks(batch, dates):
            history = _History(block.keys, block.values, block.release)
            inside = block.inside.ravel()
            columns = dict(block.keys.items())
            for name, values in features(history).items():
                columns[name] = values[inside]
            tables.append(pd.DataFrame(columns, copy=False))
    table = pd.concat(tables, ignore_index=True)
    # Rows of one series are already in date order inside its block.
    order = table["unique_id"].argsort(kind="stable")
    return table.take(order).reset_index(drop=True)


@_accept_steps
def lag_features(
    data: DataSource,
    *,
    lags: abc.Sequence[int] = (1, 7, 14),
    lag_transforms: lt.Requests | None = None,
    rolling: abc.Sequence[int] = (),
    expanding: bool = False,
    ewm: float | None = None,
    seasonal: abc.Sequence[tuple[int, int]] = (),
    statistics: abc.Sequence[str] | None = None,
    quantiles: abc.Sequence[float] | None = None,
    offset: int = 1,
    groups: abc.Sequence["LagGroup"] = (),
    num_threads: int = 1,
    freq: str | int = "D",
    origin: pd.Timestamp | str | int | None = None,
) -> pd.DataFrame:
    """Build one-step features from strictly earlier published observations.

    Args:
        data: Regular panel or data path as accepted by prepare, with ds, y and
            optional unique_id and available_at columns. Series may start and
            end on different dates.
        lags: Distinct positive offsets in periods for point features.
        lag_transforms: Map positive ages to lists of lag_transforms
            expressions. Each age is in periods, including for seasonal
            transforms. Set lags=() to request only these features.
        rolling: Distinct window lengths of at least two periods for trailing
            means and sample standard deviations by default.
        expanding: Calculate expanding statistics, by default the mean.
        ewm: Optional smoothing factor in (0, 1] for the recursive mean
            through the previous period, initialized with the first value.
        seasonal: Pairs of seasonal period and window length. For example,
            (7, 4) uses the last four matching weekdays on a daily panel.
        statistics: Override window and expanding defaults with any ordered
            subset of mean, std (sample), sum, min and max.
        quantiles: Additional linearly interpolated quantiles in (0, 1).
        offset: Age of the newest input to all windows and recursive means,
            in periods or seasonal cycles. Excludes lags and lag_transforms.
        groups: LagGroup plans whose columns are added to the same table, for
            example lags of a region, the whole panel or matching promotions.
        num_threads: Maximum concurrent calculations of own features.
        freq: Positive pandas frequency shared by all series, or the whole
            number between observations when dates are integers.
        origin: Final feature timestamp as an ISO string, pandas Timestamp or
            integer step. Defaults to the first period after a series' last
            observation.

    Returns:
        One row per series and time through origin, sorted by unique_id and
        ds, then one column per feature. A feature is NaN until every
        required input has been published strictly before the row's ds.
        No target column is returned.

    Raises:
        ValueError: For invalid panel data, configuration or numeric overflow.
    """
    spec = columnar_spec.validate(
        lags,
        rolling,
        seasonal,
        expanding,
        ewm,
        statistics,
        quantiles,
        offset,
        has_transforms=lag_transforms is not None or bool(groups),
    )
    plan = lag_plan.prepare(lag_transforms, spec.lags)
    threads = _validation.positive(num_threads, "num_threads")
    data = read_data(data)
    batches, even = _lag_panel.read(data, freq, origin)
    features = functools.partial(
        _features, spec=spec, plan=plan, threads=threads
    )
    if even:
        history = _history(*batches[0])
        columns = {**history.keys, **features(history)}
        table = pd.DataFrame(columns, copy=False)
    else:
        table = _staggered(batches, features)
    if not groups:
        return table
    design = importlib.import_module("falak_ml.forecast._grouped_design")
    return design.widen(table, data, groups, freq, origin)
