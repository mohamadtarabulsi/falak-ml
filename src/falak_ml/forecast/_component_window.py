# SPDX-License-Identifier: SUL-1.0
"""Trailing summaries of paired paths, independent across and within series."""

import math
import numbers

import numpy as np
import pandas as pd

from falak_ml.forecast._component_stats import CONSTANT, degrees, DrawMixin
from falak_ml.forecast._validation import positive

_METHODS = frozenset(
    {
        "mean",
        "sum",
        "min",
        "max",
        "median",
        "quantile",
        "var",
        "std",
        "skew",
        "kurtosis",
    }
)

# Rows from which sorted windows beat a fresh search in every window.
_LONG = 100


class _WindowValues(DrawMixin):
    """Reuses the sample reductions with timestamps on the last axis."""

    def __init__(self, windows):
        self._shape = windows.shape[:-1]
        self._values = windows.reshape(len(windows), -1, windows.shape[-1])

    def _reduced(self, values, axis="sample"):
        """Restores the time, component and sample axes for this batch."""
        return values.reshape(self._shape)


def _arguments(method, q, ddof):
    """Rejects unused arguments to avoid silently changing the statistic."""
    if callable(method):
        if q is not None or ddof is not None:
            raise ValueError("Pass q and ddof directly to the custom reducer")
        return {}
    if not isinstance(method, str) or method not in _METHODS:
        raise ValueError(f"Expected method in {sorted(_METHODS)}")
    if (q is not None) != (method == "quantile"):
        raise ValueError("Specify q for quantile only")
    if ddof is not None and method not in ("std", "var"):
        raise ValueError("Specify ddof for std or var only")
    if q is not None:
        return {"q": q}
    return {} if ddof is None else {"ddof": ddof}


def _summarize(data, first, width, method, options):
    """Computes growing prefixes, then bounded batches of full windows."""
    output = np.empty_like(data[first - 1 :])
    for stop in range(first, width):
        prefix = np.moveaxis(data[:stop], 0, -1)[None]
        output[stop - first] = method(_WindowValues(prefix), **options)[0]
    windows = np.lib.stride_tricks.sliding_window_view(data, width, axis=0)
    batch = max(1, 1_000_000 // windows[0].size)
    for start in range(0, len(windows), batch):
        values = _WindowValues(windows[start : start + batch])
        index = width - first + start
        output[index : index + batch] = method(values, **options)
    return output


def _merge(left, right):
    """Joins centered power sums of the rows before and after a cut.

    Means are stored as offsets from the last row of each set, so a high
    level doesn't cost precision. Empty sets have a count of zero.
    """
    n_left, last_left, offset_left, *left = left
    n_right, last_right, offset_right, *right = right
    count = n_left + n_right
    a, b = n_left / count, n_right / count
    delta = (last_right - last_left) + (offset_right - offset_left)
    cross = delta * delta * a * n_right
    merged = [count, last_right, offset_right - delta * a]
    merged.append(left[0] + right[0] + cross)
    if len(left) > 1:
        shift = a * right[0] - b * left[0]
        merged.append(
            left[1] + right[1] + delta * (cross * (a - b) + 3 * shift)
        )
        square = a * a * right[0] + b * b * left[0]
        tail = cross * (a * a - a * b + b * b) + 6 * square
        shift = a * right[1] - b * left[1]
        merged.append(left[2] + right[2] + delta * (delta * tail + 4 * shift))
    return merged


def _rows_back(sums, rows):
    """Moves summaries down, leaving empty sets above the first one."""
    if rows == 0:
        return sums
    return [
        np.concatenate([np.zeros_like(part[:rows]), part[:-rows]])
        for part in sums
    ]


def _power_sums(data, width, shape):
    """Builds windows of any width from windows of 1, 2, 4... rows.

    Sets are only ever joined, never subtracted, so a large value that has
    left the window doesn't leave a rounding error behind.
    """
    empty = np.zeros_like(data)
    block = [np.ones((len(data), 1)), data] + [empty] * (4 if shape else 2)
    result, covered = None, 0
    for bit in range(width.bit_length()):
        size = 1 << bit
        if width & size:
            older = _rows_back(block, covered)
            result = older if result is None else _merge(older, result)
            covered += size
        if width >> (bit + 1):
            block = _merge(_rows_back(block, size), block)
    return result[0], *result[3:]


def _tiny_steps(data):
    """Finds steps too small, next to the values, to raise to a power."""
    with np.errstate(over="ignore"):
        step = np.abs(np.diff(data, axis=0))
    step = np.where(step > 0, step, np.inf)
    smallest = np.min(step, axis=0, initial=np.inf)
    return (smallest < 1e-70 * np.abs(data).max(axis=0)).any()


def _dispersed(data, first, width, method, ddof):
    """Returns var, std, skew or kurtosis with one pass per doubling."""
    ddof = degrees(ddof, first)
    _, exponent = np.frexp(np.abs(data).max(axis=0))
    shape = method in ("skew", "kurtosis")
    sums = _power_sums(np.ldexp(data, -exponent), width, shape)
    count, second, *higher = (part[first - 1 :] for part in sums)
    if not shape:
        spread = second / (count - ddof)
        with np.errstate(over="ignore"):
            if method == "var":
                return np.ldexp(spread, 2 * exponent)
            return np.ldexp(np.sqrt(spread), exponent)
    if (second == 0).any():
        raise ValueError(CONSTANT)
    spread = second / count
    if method == "skew":
        return higher[0] / count / (spread * np.sqrt(spread))
    return higher[1] / count / (spread * spread) - 3


def _ordered(data, first, width, q):
    """Keeps long windows sorted instead of searching each one again."""
    frame = pd.DataFrame(data.reshape(len(data), -1))
    windows = frame.rolling(width, min_periods=first)
    values = (windows.median() if q is None else windows.quantile(q)).to_numpy()
    return values[first - 1 :].reshape(-1, *data.shape[1:])


def _long_windows(data, first, width, method, options):
    """Uses work that hardly grows with the window, or returns nothing."""
    if method in ("std", "var", "skew", "kurtosis") and not _tiny_steps(data):
        paths = data.reshape(len(data), -1)
        # Batches keep the intermediate sums small beside the data.
        parts = np.array_split(paths, data.size // 1_000_000 + 1, axis=1)
        values = [
            _dispersed(part, first, width, method, options.get("ddof", 0))
            for part in parts
            if part.size
        ]
        return np.hstack(values).reshape(-1, *data.shape[1:])
    if method in ("median", "quantile") and width > _LONG:
        values = _ordered(data, first, width, options.get("q"))
        return values if np.isfinite(values).all() else None
    return None


def _latest(releases, first, width):
    """Preserves nanosecond releases, including delays inside each window."""
    if releases is None:
        return None
    dates = np.empty_like(releases[first - 1 :])
    if first < width:
        prefix = np.maximum.accumulate(releases[: width - 1], axis=0)
        dates[: width - first] = prefix[first - 1 :]
    windows = np.lib.stride_tricks.sliding_window_view(releases, width, axis=0)
    dates[width - first :] = windows.max(axis=-1)
    return dates


def trailing(data, releases, window, method, *, min_periods, q, ddof):
    """Returns one rolling value per available timestamp, label and draw."""
    width = positive(window, "window")
    first = (
        width if min_periods is None else positive(min_periods, "min_periods")
    )
    width = min(width, len(data))
    if first > width:
        raise ValueError(
            "Expected min_periods no greater than window and data length"
        )
    options = _arguments(method, q, ddof)
    if callable(method):
        return _custom(data, first, width, method), _latest(
            releases, first, width
        )
    values = _long_windows(data, first, width, method, options)
    if values is None:
        reduce_window = getattr(DrawMixin, method)
        values = _summarize(data, first, width, reduce_window, options)
    return values, _latest(releases, first, width)


def expanding(data, releases, method, *, min_periods, q, ddof):
    """Reduces successive prefixes of each path."""
    first = positive(min_periods, "min_periods")
    if first > len(data):
        raise ValueError("Expected min_periods no greater than data length")
    _arguments(method, q, ddof)
    if callable(method) or method not in ("sum", "mean", "min", "max"):
        return trailing(
            data, releases, len(data), method, min_periods=first, q=q, ddof=ddof
        )
    return _accumulate(data, method)[first - 1 :], _latest(
        releases, first, len(data)
    )


def _accumulate(data, method):
    """Uses linear work for common expanding summaries."""
    if method in ("min", "max"):
        reduce_pair = np.minimum if method == "min" else np.maximum
        return reduce_pair.accumulate(data, axis=0)
    with np.errstate(over="ignore", invalid="ignore"):
        total = data.cumsum(axis=0)
        if method == "mean":
            total /= np.arange(1, len(data) + 1)[:, None, None]
            for row in np.flatnonzero(~np.isfinite(total).all(axis=(1, 2))):
                prefix = np.moveaxis(data[: row + 1], 0, -1)[None]
                total[row] = np.where(
                    np.isfinite(total[row]),
                    total[row],
                    _WindowValues(prefix).mean()[0],
                )
    return total


def _custom(data, first, width, reducer):
    """Never passes an array whose base contains later observations."""
    result = np.empty_like(data[first - 1 :])
    for row, stop in enumerate(range(first, len(data) + 1)):
        window = data[max(0, stop - width) : stop]
        for component, draw in np.ndindex(data.shape[1:]):
            values = window[:, component, draw].copy()
            values.flags.writeable = False
            result[row, component, draw] = _as_float(
                reducer(values), "a finite real scalar per window"
            )
    return result


def _as_float(raw, description):
    """Checks finite scalar output before storing as float64."""
    if isinstance(raw, numbers.Real) and not isinstance(
        raw, (bool, np.timedelta64)
    ):
        try:
            value = float(raw)
        except OverflowError as error:
            raise ValueError(f"Expected {description}") from error
        if math.isfinite(value):
            return value
    raise ValueError(f"Expected {description}")


def _decay(alpha, span, com, halflife):
    """Checks a single finite observation-based exponential decay."""
    options = {"alpha": alpha, "span": span, "com": com, "halflife": halflife}
    specified = {k: v for k, v in options.items() if v is not None}
    if len(specified) != 1:
        raise ValueError("Specify exactly one of alpha, span, com or halflife")
    key, raw = specified.popitem()
    value = _as_float(raw, f"numeric {key}")
    if (
        (key == "alpha" and not 0 < value <= 1)
        or (key == "span" and value < 1)
        or (key == "com" and value < 0)
        or (key == "halflife" and value <= 0)
    ):
        raise ValueError(f"Invalid {key}")
    if key == "halflife":
        # exp(-log(2)/h) can round to one even for a finite half-life.
        return {"alpha": -math.expm1(-math.log(2.0) / value)}
    return {key: value}


def exponential(
    data,
    releases,
    method,
    *,
    min_periods,
    alpha,
    span,
    com,
    halflife,
    adjust,
    bias,
):
    """Computes independent exponential summaries per component and path."""
    if not isinstance(method, str) or method not in (
        "mean",
        "std",
        "var",
        "sum",
    ):
        raise ValueError("Expected mean, std, var or sum")
    if not isinstance(adjust, bool) or not isinstance(bias, bool):
        raise ValueError("Expected boolean adjust and bias")
    dispersion = method in ("std", "var")
    if bias and not dispersion:
        raise ValueError("Specify bias for std or var only")
    if method == "sum" and not adjust:
        raise ValueError("EWM sum requires adjust=True")
    minimum = 2 if dispersion and not bias else 1
    first = (
        minimum if min_periods is None else positive(min_periods, "min_periods")
    )
    if not minimum <= first <= len(data):
        raise ValueError(
            f"Expected min_periods between {minimum} and data length"
        )
    decay = _decay(alpha, span, com, halflife)
    frame = pd.DataFrame(data.reshape(len(data), -1))
    weighted = frame.ewm(**decay, min_periods=first, adjust=adjust)
    summarize = getattr(weighted, method)
    result = summarize(bias=bias) if dispersion else summarize()
    values = result.to_numpy()[first - 1 :].reshape(-1, *data.shape[1:])
    if releases is not None:
        releases = np.maximum.accumulate(releases, axis=0)[first - 1 :]
    return values, releases
