# SPDX-License-Identifier: SUL-1.0
"""Convert aligned observations or sample paths between nested calendars."""

import warnings
import zoneinfo

import numpy as np
import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _validation
from falak_ml.forecast.components import Components

_REDUCERS = {
    "sum": np.add,
    "mean": np.add,
    "min": np.minimum,
    "max": np.maximum,
}
_AGGREGATE = (*_REDUCERS, "first", "last")
_EXPAND = ("repeat", "distribute")
_DAY = 86_400_000_000_000


def _frequency(freq):
    """Accepts ticks and anchored calendars labeling period starts."""
    if not isinstance(freq, str) or not freq.strip():
        raise ValueError("Expected a frequency string")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", FutureWarning)
            rule = _frequencies.rule(freq)
        if isinstance(rule, _frequencies.FIXED):
            if rule.n > 0 and _DAY % rule.nanos == 0:
                return rule
        elif rule.n == 1 and isinstance(
            rule,
            (
                pd.offsets.Week,
                pd.offsets.MonthBegin,
                pd.offsets.QuarterBegin,
                pd.offsets.YearBegin,
            ),
        ):
            return rule
    except (ValueError, OverflowError, FutureWarning) as error:
        raise ValueError(f"Invalid frequency {freq!r}") from error
    raise ValueError(
        "Use ticks dividing one day, D, W, MS, QS or YS with optional anchors"
    )


def _rules(fine, coarse):
    """Rejects reversed grids and pairs that could silently split a period."""
    high = _frequency(fine)
    low = _frequency(coarse)
    if isinstance(high, _frequencies.FIXED):
        if not isinstance(low, _frequencies.FIXED) or (
            high.nanos < low.nanos and low.nanos % high.nanos == 0
        ):
            return high, low
    elif isinstance(high, pd.offsets.MonthBegin):
        if isinstance(low, (pd.offsets.QuarterBegin, pd.offsets.YearBegin)):
            return high, low
    elif isinstance(high, pd.offsets.QuarterBegin):
        if (
            isinstance(low, pd.offsets.YearBegin)
            and (high.startingMonth - low.month) % 3 == 0
        ):
            return high, low
    raise ValueError(f"Cannot nest {fine!r} periods inside {coarse!r}")


def _floor(stamp, rule):
    """Finds the start of a calendar bin, using elapsed time within a day."""
    midnight = stamp.normalize()
    if isinstance(rule, pd.offsets.Day):
        return midnight
    if isinstance(rule, pd.offsets.Tick):
        return midnight + ((stamp.value - midnight.value) // rule.nanos) * rule
    return rule.rollback(midnight)


def _edges(series, rule, timezone):
    """Returns local interval boundaries, including the exclusive final one."""
    try:
        zone = zoneinfo.ZoneInfo(timezone)
    except (TypeError, ValueError, KeyError) as error:
        raise ValueError("Expected an IANA timezone name") from error
    dates = series.dates.tz_localize("UTC").tz_convert(zone)
    edges = pd.date_range(dates[0], periods=len(dates) + 1, freq=rule)
    if dates[0] != _floor(dates[0], rule) or not dates.equals(edges[:-1]):
        raise ValueError("Input must cover a complete aligned calendar at freq")
    return edges.as_unit("ns")


def _releases(series, edges):
    """Uses the final nanosecond of each source period if dates are omitted."""
    releases = series.available_at
    if releases is not None:
        return releases.to_numpy()
    ends = edges[1:].tz_convert(None).to_numpy() - np.timedelta64(1, "ns")
    return np.broadcast_to(ends[:, None], series.shape[:2])


def _positions(fine, coarse):
    """Locates every bin edge, rejecting periods split across bins."""
    positions = fine.get_indexer(coarse)
    if (positions < 0).any():
        raise ValueError("The two calendars do not have aligned boundaries")
    return positions


def _reduce(values, positions, method):
    """Reduces the time axis without mixing components or simulation paths."""
    if method == "first":
        return values[positions[:-1]]
    if method == "last":
        return values[positions[1:] - 1]
    with np.errstate(over="raise", invalid="raise"):
        try:
            result = _REDUCERS[method].reduceat(
                values[: positions[-1]], positions[:-1], axis=0
            )
        except FloatingPointError as error:
            raise ValueError("Aggregation overflow") from error
    if method == "mean":
        result /= np.diff(positions)[:, None, None]
    return result


def _aggregate(series, fine, rule, method, partial):
    """Keeps full intervals, trimming only at the outer edges if requested."""
    start = _floor(fine[0], rule)
    coarse = pd.date_range(start, end=fine[-1], freq=rule).as_unit("ns")
    if partial == "raise" and (start != fine[0] or coarse[-1] != fine[-1]):
        raise ValueError("Incomplete boundary period, consider partial='trim'")
    if start < fine[0]:
        coarse = coarse[1:]
    if len(coarse) < 2:
        raise ValueError("No complete output periods")
    positions = _positions(fine, coarse)
    values = _reduce(series.to_array(), positions, method)
    # Wait for every input, even for first or last, so changing the
    # reducer does not change the information available at the origin.
    releases = np.maximum.reduceat(
        _releases(series, fine)[: positions[-1]], positions[:-1], axis=0
    )
    return coarse, values, releases


def _expand(series, coarse, rule, method, limit):
    """Splits intervals into equal shares or carries the same level forward."""
    capacity = limit // (series.shape[1] * series.shape[2])
    if isinstance(rule, pd.offsets.Tick) and not isinstance(
        rule, pd.offsets.Day
    ):
        duration = coarse[-1].value - coarse[0].value
        if duration > rule.nanos * capacity:
            raise ValueError("Requested expansion exceeds max_cells")
    fine = pd.date_range(coarse[0], end=coarse[-1], freq=rule).as_unit("ns")
    counts = np.diff(_positions(fine, coarse))
    if len(fine) - 1 > capacity:
        raise ValueError("Requested expansion exceeds max_cells")
    values = series.to_array()
    if method == "distribute":
        values /= counts[:, None, None]
    releases = np.repeat(_releases(series, coarse), counts, axis=0)
    starts = fine[:-1].tz_convert(None).to_numpy()
    releases = np.maximum(releases, starts[:, None])
    return fine, np.repeat(values, counts, axis=0), releases


def resample(
    data: Components | pd.DataFrame,
    *,
    freq: str,
    to: str,
    method: str,
    partial: str = "raise",
    timezone: str = "UTC",
    max_cells: int = 5_000_000,
) -> Components:
    """Resamples aligned observations or draws, retaining publication times.

    Each timestamp labels a period start. A coarse period covers whole fine
    periods. Use a timezone to compute calendar boundaries in local time.
    Released values are never made available earlier by resampling.

    Args:
        data: Dense Components or long observations accepted by
            Components.from_frame. Only y is resampled.
        freq: Input frequency, e.g. "15min", "h", "D", "W-MON" or "MS".
        to: Output frequency, e.g. "D", "W-SUN", "MS", "QS-FEB", "YS-JUL".
        method: Aggregate by sum, mean, first, last, min or max. Expand
            levels with repeat or split totals evenly with distribute.
        partial: Reject incomplete boundary periods ("raise") or discard
            them ("trim") on aggregation. Interior gaps always fail.
        timezone: IANA timezone used to interpret calendar boundaries.
            Input and output timestamps follow Falak's UTC convention.
        max_cells: Maximum expanded time x component x sample cells.

    Returns:
        Components with naive UTC labels and explicit release times for
        every value. The default source release is one nanosecond before
        the next source period starts.

    Raises:
        ValueError: For unsupported frequencies, misaligned calendars,
            missing periods or an expansion larger than max_cells.
    """
    if not isinstance(method, str) or method not in (*_AGGREGATE, *_EXPAND):
        raise ValueError(f"Expected a method in {_AGGREGATE + _EXPAND}")
    if not isinstance(partial, str) or partial not in ("raise", "trim"):
        raise ValueError("Expected partial='raise' or 'trim'")
    limit = _validation.positive(max_cells, "max_cells")
    series = (
        data if isinstance(data, Components) else Components.from_frame(data)
    )
    if method in _EXPAND:
        if partial != "raise":
            raise ValueError("Only aggregation supports partial='trim'")
        target, source = _rules(to, freq)
        edges, values, releases = _expand(
            series, _edges(series, source, timezone), target, method, limit
        )
    else:
        source, target = _rules(freq, to)
        edges, values, releases = _aggregate(
            series, _edges(series, source, timezone), target, method, partial
        )
    return Components(
        values,
        dates=edges[:-1].tz_convert(None),
        components=series.components,
        available_at=releases,
        static=series.static,
    )
