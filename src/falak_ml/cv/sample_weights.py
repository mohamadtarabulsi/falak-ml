# SPDX-License-Identifier: SUL-1.0
"""Training-fold weights for overlapping observations.

Pass only training rows. Estimating the return cap or concurrency profile
from a held-out window would expose its outcomes during fitting.
"""

from collections import abc
import datetime
import math
import statistics

from falak_ml.cv import intervals

Values = abc.Collection[float | None]


def _uniqueness(
    data: intervals.LabelIntervals,
    series_ids: abc.Sequence[abc.Hashable],
) -> list[float]:
    """Integrates inverse concurrency separately for every series."""
    # Starts sort before ends at the same time so a zero-duration label
    # enters the active set before its own removal.
    events: dict[abc.Hashable, list[tuple[datetime.timedelta, bool, int]]] = {}
    for row, key in enumerate(series_ids):
        if key is None or key != key:
            raise ValueError("Missing series identifier")
        events.setdefault(key, []).extend(
            [(data.starts[row], False, row), (data.ends[row], True, row)]
        )
    integral = [0.0] * len(series_ids)
    for series in events.values():
        active = set()
        previous = intervals.ZERO
        for instant, ending, row in sorted(series):
            if active and instant != previous:
                share = (instant - previous).total_seconds() / len(active)
                for index in active:
                    integral[index] += share
            if ending:
                active.remove(row)
            else:
                active.add(row)
            previous = instant
    result = []
    for index, area in enumerate(integral):
        length = (data.ends[index] - data.starts[index]).total_seconds()
        result.append(min(area / length, 1.0) if length else 1.0)
    return result


def _unit_mean(values: list[float]) -> list[float]:
    mean = statistics.fmean(values)
    if mean <= 0 or not math.isfinite(mean):
        raise ValueError("Weights need positive finite total mass")
    return [value / mean for value in values]


def _checked(values: Values) -> list[float]:
    numbers = [0.0 if value is None else float(value) for value in values]
    if not all(map(math.isfinite, numbers)):
        raise ValueError("Use finite values or None for missing observations")
    return numbers


def _attribution(returns: Values) -> list[float]:
    magnitudes = list(map(abs, _checked(returns)))
    ranked = sorted(magnitudes)
    index = 0.95 * (len(ranked) - 1)
    low = ranked[math.floor(index)]
    high = ranked[math.ceil(index)]
    cap = low + (index % 1) * (high - low)
    # A zero percentile would erase the few nonzero returns in sparse data.
    if cap > 0:
        magnitudes = [min(value, cap) for value in magnitudes]
    if not any(magnitudes):
        return [1.0] * len(returns)
    floor = 0.1 * statistics.fmean(magnitudes)
    return _unit_mean([max(value, floor) for value in magnitudes])


def _liquidity(values: Values) -> list[float]:
    logs = [math.log1p(max(value, 0.0)) for value in _checked(values)]
    minimum = min((value for value in logs if value > 0), default=1.0)
    return _unit_mean([value or minimum for value in logs])


def _factors(
    data: intervals.LabelIntervals,
    half_life: datetime.timedelta | None,
    realized_returns: Values | None,
    liquidity: Values | None,
) -> abc.Iterator[list[float]]:
    if half_life is not None:
        if not intervals.duration(half_life):
            raise ValueError("Half-life must be positive")
        latest = max(data.starts)
        yield [0.5 ** ((latest - time) / half_life) for time in data.starts]
    if realized_returns is not None:
        yield _attribution(realized_returns)
    if liquidity is not None:
        yield _liquidity(liquidity)


def compute_sample_weights(
    timestamps: intervals.Times,
    *,
    label_ends: intervals.Times,
    series_ids: abc.Collection[abc.Hashable] | None = None,
    realized_returns: Values | None = None,
    liquidity: Values | None = None,
    half_life: datetime.timedelta | None = None,
    clock: intervals.Clock = intervals.wall_time,
    normalize: bool = True,
) -> list[float]:
    """Combines mean inverse concurrency with optional weighting factors.

    Within each series, an interval shares each instant equally with all
    other active labels. Its uniqueness is the time average of that share.
    A label with zero duration gets a uniqueness of one.

    Args:
        timestamps: Training decisions in original order.
        label_ends: Inclusive realized label ends.
        series_ids: Series per row. By default all rows share one series.
        realized_returns: Returns for the training rows. Absolute returns
            are capped at the 95th percentile when positive, then floored
            at a tenth of their mean. Missing values count as zero.
        liquidity: Positive activity measures weighted by log(1 + activity).
            Missing or nonpositive entries receive the smallest observed
            positive weight. An entirely absent factor is neutral.
        half_life: Positive age for halving a weight relative to the newest.
        clock: Elapsed-time mapping for overlap and age.
        normalize: Scale the final weights to unit mean.

    Returns:
        One weight per training observation in original order.

    Raises:
        ValueError: Invalid time, width, value or input length.
    """
    size = len(timestamps)
    for values in (label_ends, series_ids, realized_returns, liquidity):
        if values is not None and len(values) != size:
            raise ValueError("Need one value per training row")
    if size == 0:
        return []
    data = intervals.labels(timestamps, label_ends=label_ends, clock=clock)
    weights = _uniqueness(
        data, [0] * size if series_ids is None else series_ids
    )
    for factor in _factors(data, half_life, realized_returns, liquidity):
        weights = [weight * item for weight, item in zip(weights, factor)]
    return _unit_mean(weights) if normalize else weights
