# SPDX-License-Identifier: SUL-1.0
"""Builds panel regression features at each forecast origin."""

from collections import abc
import dataclasses
import numbers
from typing import Any

import numpy as np
from numpy import typing as npt
import pandas as pd

from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _frequencies
from falak_ml.forecast import _model_output
from falak_ml.forecast import _regression_releases

Array = npt.NDArray[np.float64]
Transform = abc.Callable[[Array], Array]
_KEYS = ["unique_id", "ds"]


def _calendar(dates: pd.DatetimeIndex) -> Array:
    """Encodes periodic calendar features on target dates."""
    weekday = dates.day_of_week
    fraction = (dates.hour + dates.minute / 60 + dates.second / 3600) / 24
    year = (dates.day_of_year - 1 + fraction) / (365 + dates.is_leap_year)
    cycles = 2 * np.pi * np.column_stack((fraction, weekday / 7, year))
    return np.column_stack((np.sin(cycles), np.cos(cycles), weekday >= 5))


def _numeric(frame: pd.DataFrame) -> Array:
    """Rejects missing and non-numeric features before fitting."""
    if any(dtype.kind not in "iufb" for dtype in frame.dtypes):
        raise ValueError("Targets and covariates must be real numbers.")
    values = frame.to_numpy(dtype=float, na_value=np.nan)
    if not np.isfinite(values).all():
        raise ValueError("Targets and covariates must be finite.")
    return values


def _ordered(frame: pd.DataFrame) -> pd.DataFrame:
    """Orders a dense panel and preserves the caller's original row order."""
    if (
        not isinstance(frame, pd.DataFrame)
        or not frame.columns.is_unique
        or frame.empty
        or not set(_KEYS).issubset(frame)
        or frame[_KEYS].isna().any().any()
        or frame["ds"].dtype.kind != "M"
    ):
        raise ValueError("Expected a nonempty panel keyed by unique_id and ds.")
    return frame.reset_index(drop=True).sort_values(_KEYS)


def _check_grid(
    frame: pd.DataFrame, ids: np.ndarray, dates: pd.DatetimeIndex
) -> None:
    """Checks for missing, duplicated or shifted time steps before reshaping."""
    if not np.array_equal(frame["unique_id"], np.repeat(ids, len(dates))) or (
        not np.array_equal(frame["ds"], np.tile(dates.to_numpy(), len(ids)))
    ):
        raise ValueError(
            "Both panels must share a complete, regular time grid."
        )


@dataclasses.dataclass(frozen=True)
class Panel:
    """Stores fields in matrices indexed by series and time."""

    targets: Array
    known: Array
    keys: pd.DataFrame
    horizon: int
    # Publication times stay in the original input order for positional joins.
    releases: pd.DatetimeIndex | None = dataclasses.field(
        default=None, kw_only=True
    )
    known_at: pd.DatetimeIndex | None = dataclasses.field(
        default=None, kw_only=True
    )


def target_panel(
    history: pd.DataFrame, future: pd.DataFrame, freq: str
) -> Panel:
    """Checks targets without imposing release rules on unused covariates."""
    return make_panel(history, future, freq, calendar=False, use_known=False)


def make_panel(
    history: pd.DataFrame,
    future: pd.DataFrame | None,
    freq: str,
    calendar: bool,
    *,
    use_known: bool = True,
) -> Panel:
    """Checks publication times before a model can consume a full window."""
    panel = aligned_panel(history, future, freq, calendar)
    if future is None:
        return panel
    releases, known_at = _regression_releases.checked(
        history,
        future,
        use_known=use_known and len(future.columns) > len(_KEYS),
    )
    return dataclasses.replace(panel, releases=releases, known_at=known_at)


def padded_panel(
    history: pd.DataFrame, future: pd.DataFrame, freq: str, *, use_known: bool
) -> Panel:
    """Aligns series that end together, with NaN before each first date."""
    lengths = history["unique_id"].value_counts()
    if lengths.nunique() < 2:
        return make_panel(history, future, freq, False, use_known=use_known)
    _regression_releases.checked(history, future, use_known=use_known)
    longest = history.loc[history["unique_id"] == lengths.index[0], "ds"]
    grid = pd.MultiIndex.from_product(
        [lengths.index.sort_values(), longest.sort_values()], names=_KEYS
    )
    keys = pd.MultiIndex.from_frame(history[_KEYS])
    absent = ~grid.isin(keys)
    gaps = absent.reshape(len(lengths), -1)
    if (
        len(grid) - absent.sum() != len(history)
        or (gaps[:, 1:] > gaps[:, :-1]).any()
    ):
        raise ValueError("Series must share a regular grid and a last date.")
    dense = history.set_index(keys).drop(columns=_KEYS).reindex(grid)
    dense.loc[absent] = 0
    panel = aligned_panel(dense.reset_index(), future, freq, False)
    empty = np.pad(gaps, ((0, 0), (0, panel.horizon)))[..., None]
    return dataclasses.replace(
        panel,
        targets=np.where(gaps, np.nan, panel.targets),
        known=np.where(empty, np.nan, panel.known),
    )


def aligned_panel(
    history: pd.DataFrame,
    future: pd.DataFrame | None,
    freq: str,
    calendar: bool,
) -> Panel:
    """Aligns a grid for callers that validate their own publication masks."""
    history = _ordered(history)
    if future is None:
        future = history.drop(columns="y").iloc[:0]
    else:
        future = _ordered(future)
    if "y" in future or set(history) != set(future) | {"y"}:
        raise ValueError("Only history may contain y. Covariates must match.")
    ids = history["unique_id"].unique()
    size = len(ids)
    count = len(history) // size
    horizon = len(future) // size
    if (
        not isinstance(freq, str)
        or not freq.strip()
        or _frequencies.rule(freq).n <= 0
    ):
        raise ValueError("Expected a positive frequency.")
    dates = pd.date_range(
        history["ds"].iloc[0],
        periods=count + horizon,
        freq=_frequencies.rule(freq),
    )
    _check_grid(history, ids, dates[:count])
    _check_grid(future, ids, dates[count:])
    targets = _numeric(history[["y"]]).reshape(size, count).copy()
    columns = [name for name in future.columns if name not in _KEYS]
    known = np.concatenate(
        (
            _numeric(history[columns]).reshape(size, count, len(columns)),
            _numeric(future[columns]).reshape(size, horizon, len(columns)),
        ),
        axis=1,
    )
    if calendar:
        features = _calendar(dates)
        shared = np.broadcast_to(features, (size, *features.shape))
        known = np.concatenate((known, shared), axis=2)
    return Panel(targets, known, future[_KEYS].copy(), horizon)


def _transform(windows: Array, transform: Transform) -> Array:
    """Calls a custom feature once per origin with a copy of past values."""
    size, count, width = windows.shape
    result = np.empty((size, count))
    rule = "A transform must return one finite value per ID, but"
    rule = f"{rule} the one for {width} values"
    for index, window in enumerate(windows.transpose(1, 0, 2)):
        feature = errors.call("transform", transform, window.copy())
        with errors.checking("transform"):
            feature = _model_output.numbers(rule, feature, size, "iufb")
        result[:, index] = feature
    return result


def exact_scale(values: Array) -> Array:
    """Finds a divisor per series that gives every value back bit for bit.

    Dividing by the largest value and multiplying again can move a repeated
    value by roundoff, which would count as a predicted change. A power of
    two divides exactly. A constant series is divided by its own size, since
    averages and smoothed levels of ones are exact.
    """
    peak = np.max(np.abs(values), axis=1, keepdims=True)
    power = np.ldexp(1.0, np.frexp(peak)[1] - 1)
    flat = values.min(axis=1) == values.max(axis=1)
    return np.where(flat[:, None] & (peak > 0), peak, power)


def _rolling_deviation(values: Array, width: int, deviations: Array) -> Array:
    """Avoids scaling accumulated rolling roundoff into a predictor.

    Sliding variance subtracts two nearby terms. On a trend or a repeated
    cycle this can produce a varying feature even when all windows have
    the same spread. Recheck suspect series with centered windows before
    treating their deviations as constant.
    """
    scale = np.max(np.abs(values), axis=1)
    suspect = np.ptp(deviations, axis=1) <= np.sqrt(np.finfo(float).eps) * scale
    for index in np.flatnonzero(suspect):
        if np.ptp(deviations[index]) == 0:
            continue
        precision = 32 * np.finfo(float).eps * scale[index]
        series = values[index]
        if np.ptp(np.diff(series)) <= precision:
            deviations[index] = series[:width].std()
            continue
        # Bound extra memory even for very wide rolling windows.
        windows = np.lib.stride_tricks.sliding_window_view(series, width)
        windows = windows[-deviations.shape[1] :]
        chunk = max(1, 65536 // width)
        for start in range(0, len(windows), chunk):
            section = slice(start, start + chunk)
            deviations[index, section] = windows[section].std(axis=1)
        if np.ptp(deviations[index]) <= precision:
            deviations[index] = deviations[index, 0]
    return deviations


def _lag_view(values: Array, lags: tuple[int, ...], width: int) -> Array | None:
    """Returns evenly spaced lags as a view, which needs no memory.

    The table repeats each target once per lag, so a copy for 30 lags takes
    30 times the space of the history. Other lags return None.
    """
    steps = {after - before for before, after in zip(lags, lags[1:])} or {1}
    if len(steps) > 1 or 0 in steps:
        return None
    (step,) = steps
    windows = np.lib.stride_tricks.sliding_window_view(values, width, axis=1)
    start = width - lags[0]
    stop = start - step * len(lags)
    return windows[..., start : None if stop < 0 else stop : -step]


@dataclasses.dataclass(frozen=True)
class Features:
    """Defines historical features, with one row per series and origin."""

    lags: tuple[int, ...]
    windows: tuple[int, ...]
    ewm: tuple[float, ...]
    transforms: tuple[tuple[int, Transform], ...]

    @property
    def width(self) -> int:
        """Returns the number of observations required at an origin."""
        return max(
            (1, *self.lags, *self.windows, *(w for w, _ in self.transforms))
        )

    @property
    def same_units(self) -> tuple[bool, ...]:
        """Marks the columns in units of the target. Transforms may differ."""
        fixed = len(self.lags) + 2 * len(self.windows)
        return (
            (True,) * fixed
            + (False,) * len(self.transforms)
            + (True,) * len(self.ewm)
        )

    def history(self, values: Array) -> Array:
        """Computes rolling features once for all historical origins."""
        if self.lags and not (self.windows or self.ewm or self.transforms):
            view = _lag_view(values, self.lags, self.width)
            if view is not None:
                return view
        frame = pd.DataFrame(values.T)
        start = self.width - 1
        trailing = []
        for width in self.windows:
            rolling = frame.rolling(width)
            trailing.extend(
                (
                    rolling.mean().to_numpy().T[:, start:],
                    _rolling_deviation(
                        values,
                        width,
                        rolling.std(ddof=0).to_numpy(copy=True).T[:, start:],
                    ),
                )
            )
        means = [
            frame.ewm(alpha=alpha, adjust=False).mean().to_numpy().T[:, start:]
            for alpha in self.ewm
        ]
        windows = np.lib.stride_tricks.sliding_window_view(
            values, self.width, axis=1
        )
        return self._stack(windows, trailing, means)

    def advance(self, values: Array, previous: Array) -> Array:
        """Updates the last origin after one recursive prediction."""
        trailing = []
        for width in self.windows:
            block = values[:, -width:]
            trailing.extend(
                (
                    block.mean(axis=1, keepdims=True),
                    block.std(axis=1, keepdims=True),
                )
            )
        means = [
            (alpha * values[:, -1] + (1 - alpha) * previous[:, index])[:, None]
            for index, alpha in enumerate(self.ewm, start=-len(self.ewm))
        ]
        return self._stack(values[:, None, :], trailing, means)[:, 0]

    def _stack(
        self, windows: Array, trailing: list[Array], means: list[Array]
    ) -> Array:
        """Orders columns consistently for fitting and prediction."""
        features = [windows[..., -lag] for lag in self.lags]
        features.extend(trailing)
        for width, function in self.transforms:
            features.append(_transform(windows[..., -width:], function))
        return np.stack([*features, *means], axis=2)


def _whole(value: Any) -> bool:
    """Tells whole numbers from truth values and lengths of time."""
    return isinstance(value, numbers.Integral) and not isinstance(
        value, (bool, np.timedelta64)
    )


def length(value: int) -> int:
    """Normalizes integer widths before subtraction or negative indexing."""
    if not _whole(value) or value <= 0:
        message = "Lags and window lengths must be positive integers."
        if _whole(value) and value < 0:
            message += f" They count back in time: pass {-value}, not {value}."
        raise ValueError(message)
    return int(value)


def periods(values: abc.Iterable[int], name: str) -> tuple[int, ...]:
    """Normalizes lags or windows, and explains what one number could mean."""
    if _whole(values):
        message = f"{name} must be a sequence of positive integers."
        if values > 0:
            message += (
                f" Pass [{values}] for {values} alone, or "
                f"range(1, {values + 1}) for 1 to {values}."
            )
        raise TypeError(message)
    return tuple(map(length, values))


def alpha(value: float) -> float:
    """Validates one exponential weight."""
    if (
        isinstance(value, (bool, np.timedelta64))
        or not isinstance(value, numbers.Real)
        or not 0 < value <= 1
    ):
        raise ValueError("Each ewm alpha must lie in (0, 1].")
    return float(value)


def recipe(
    lags: abc.Sequence[int],
    windows: abc.Sequence[int],
    ewm: abc.Sequence[float],
    transforms: abc.Mapping[int, Transform] | None,
) -> Features:
    """Collects the requested target features and rejects an empty set."""
    spec = Features(
        periods(lags, "lags"),
        periods(windows, "windows"),
        tuple(map(alpha, ewm)),
        tuple((length(w), fn) for w, fn in (transforms or {}).items()),
    )
    if not any((spec.lags, spec.windows, spec.ewm, spec.transforms)):
        raise ValueError("Choose at least one target history feature.")
    if not all(callable(fn) for _, fn in spec.transforms):
        raise TypeError("Each transform must be callable.")
    return spec
