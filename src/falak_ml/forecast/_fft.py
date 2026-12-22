# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Darts 0.48.1, Copyright 2019 Unit8 SA.
# darts/models/forecasting/fft.py
# Changes: vectorized phase alignment, FFT autocorrelation and trend fitting.
"""Calendar alignment and trend fitting for real Fourier forecasts."""

import math
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _frequencies

# Each candidate specifies a lag, tolerance, rank budget and calendar phase.
_CANDIDATES = {
    pd.offsets.MonthBegin: ((12, 1, 0, ("month",)),),
    pd.offsets.MonthEnd: ((12, 1, 0, ("month",)),),
    pd.offsets.Day: (
        (365, 5, 20, ("month", "day")),
        (30, 2, 2, ("day",)),
        (7, 0, 0, ("weekday",)),
    ),
    pd.offsets.Hour: (
        (8760, 100, 100, ("month", "day", "hour")),
        (730, 10, 30, ("day", "hour")),
        (168, 3, 10, ("weekday", "hour")),
        (24, 1, 1, ("hour",)),
    ),
    pd.offsets.Minute: (
        (1440, 20, 50, ("hour", "minute")),
        (60, 4, 3, ("minute",)),
    ),
}
_FIELDS = frozenset(
    (
        "month",
        "quarter",
        "day",
        "dayofyear",
        "weekday",
        "dayofweek",
        "hour",
        "minute",
        "second",
        "microsecond",
        "nanosecond",
    )
)


def matches(value: Any) -> str | tuple[str, ...]:
    """Freezes explicit calendar fields or requests automatic selection."""
    if value is None or (isinstance(value, str) and value == "auto"):
        return "auto"
    if isinstance(value, str):
        value = (value,)
    if not isinstance(value, (tuple, list, set, frozenset)) or any(
        not isinstance(name, str) or name not in _FIELDS for name in value
    ):
        raise ValueError("required_matches needs calendar fields or 'auto'")
    return tuple(sorted(set(value)))


def _seasonal(acf: np.ndarray, lag: int, margin: int, budget: int) -> bool:
    """Ranks mean autocorrelation near a candidate lag against its neighbors."""
    left = lag - margin
    right = lag + margin + 1
    score = acf[left:right].mean()
    if score <= 0:
        return False
    better = np.count_nonzero(acf[max(1, lag // 4) : left] > score)
    better += np.count_nonzero(acf[right : lag * 5 // 4 + 1] > score)
    return better <= budget


def _infer(values: np.ndarray, freq: pd.DateOffset) -> tuple[str, ...]:
    """Tests long cycles first, using one zero-padded FFT for all candidates."""
    candidates = _CANDIDATES.get(type(freq), ())
    if not candidates or np.ptp(values) == 0:
        return ()
    centered = values - values.mean()
    centered /= np.max(np.abs(centered))
    size = 1 << (2 * len(values) - 1).bit_length()
    spectrum = np.fft.rfft(centered, n=size)
    covariance = np.fft.irfft(np.abs(spectrum) ** 2, n=size)[: len(values)]
    acf = covariance / covariance[0]
    for lag, margin, budget, fields in candidates:
        # A day takes 12 steps of two hours. A week takes 7 steps of two days.
        lag //= math.gcd(lag, freq.n)
        margin, budget = margin // freq.n, budget // freq.n
        # Steps of whole cycles, such as 60 days, need no alignment.
        enough = lag > 1 and len(values) >= lag * 1.25
        if enough and _seasonal(acf, lag, margin, budget):
            return fields
    return ()


def _start(dates: pd.DatetimeIndex, fields: tuple[str, ...]) -> int | None:
    """Finds the first matching phase, keeping at least four samples."""
    if not fields:
        return 0
    mask = np.ones(len(dates) - 1, dtype=bool)
    for name in fields:
        part = _frequencies.field(dates, name)
        mask &= part[:-1] == part[-1]
    indices = np.flatnonzero(mask[:-3])
    return int(indices[0]) if indices.size else None


def _curve(
    values: np.ndarray, horizon: int, trend: str, degree: int
) -> np.ndarray:
    """Fits on scaled time and extrapolates a polynomial or log-linear trend."""
    exponential = trend == "exp"
    if exponential and np.any(values <= 0):
        raise ValueError("Exponential trend requires strictly positive targets")
    degree = 1 if exponential else degree
    n = values.shape[1]
    if n <= degree:
        raise ValueError("trend_poly_degree must be smaller than the history")
    t = np.linspace(-1, 1, n)
    design = np.polynomial.polynomial.polyvander(t, degree)
    coef, _, rank, _ = np.linalg.lstsq(
        design, np.log(values.T) if exponential else values.T, rcond=None
    )
    if rank != degree + 1:
        raise ValueError("Ill-conditioned trend fit. Lower trend_poly_degree.")
    grid = 2 * np.arange(n + horizon, dtype=float) / (n - 1) - 1
    with np.errstate(over="ignore", invalid="ignore"):
        curve = np.polynomial.polynomial.polyval(grid, coef)
        if exponential:
            curve = np.exp(curve)
    if not np.isfinite(curve).all():
        raise ValueError("Nonfinite FFT trend. Check the horizon or degree.")
    return curve


def _cycle(values: np.ndarray, horizon: int, harmonics: int) -> np.ndarray:
    """Retains the mean and the strongest real Fourier pairs."""
    size = values.shape[1]
    spectrum = np.fft.rfft(values, axis=1)
    power = np.abs(spectrum[:, 1:]) ** 2
    if size % 2 == 0:
        # The Nyquist frequency has no distinct negative-frequency partner.
        power[:, -1] *= 0.5
    order = np.argsort(-power, axis=1, kind="stable")
    np.put_along_axis(spectrum, order[:, harmonics:] + 1, 0, axis=1)
    cycle = np.fft.irfft(spectrum, n=size, axis=1)
    return cycle[:, np.arange(horizon) % size]


def _aligned(
    residual: np.ndarray,
    dates: pd.DatetimeIndex,
    required: str | tuple[str, ...],
    horizon: int,
    harmonics: int,
) -> np.ndarray:
    """Batches series with a common start after per-series phase detection."""
    if not required:
        return _cycle(residual, horizon, harmonics)
    groups: dict[int, list[int]] = {}
    starts = {}
    for index, row in enumerate(residual):
        fields = _infer(row, dates.freq) if required == "auto" else required
        if fields not in starts:
            starts[fields] = _start(dates, fields)
        start = starts[fields]
        if start is None and required != "auto":
            raise ValueError(
                "No matching calendar phase with four observations"
            )
        groups.setdefault(start or 0, []).append(index)
    result = np.empty((len(residual), horizon))
    for start, ids in groups.items():
        result[ids] = _cycle(residual[ids, start:], horizon, harmonics)
    return result


def forecast(
    values: np.ndarray,
    dates: pd.DatetimeIndex,
    horizon: int,
    line: np.ndarray | None,
    *,
    harmonics: int,
    trend: str | None = None,
    trend_poly_degree: int = 3,
    required_matches: str | tuple[str, ...] = (),
    legacy: bool = True,
) -> np.ndarray:
    """Fits a full-history trend before aligning the residual spectrum."""
    if required_matches == "auto" and legacy and dates.freq.n != 1:
        # Version 0.7 never aligned a grid such as 2h or 15min. Models pickled
        # by it pass no setting.
        required_matches = ()
    if trend:
        line = _curve(values, horizon, trend, trend_poly_degree)
    if line is None:
        return _aligned(values, dates, required_matches, horizon, harmonics)
    n = values.shape[1]
    cycle = _aligned(
        values - line[:, :n], dates, required_matches, horizon, harmonics
    )
    return line[:, n:] + cycle
