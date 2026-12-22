# SPDX-License-Identifier: SUL-1.0
"""Select local differences using only the available training history."""

import dataclasses

import numpy as np
import pandas as pd
import scipy

from falak_ml.forecast import _ragged
from falak_ml.forecast import _validation
from falak_ml.forecast.data import DataSource


def kpss(values: np.ndarray) -> float:
    """Returns the level-stationarity statistic with a Bartlett kernel."""
    size = len(values)
    centered = values - values.mean()
    variance = centered @ centered
    if not variance or np.all(values == values[0]):
        return 0.0
    # A short Newey-West bandwidth leaves power for short training windows.
    bandwidth = int(4 * (size / 100) ** 0.25)
    for lag in range(1, bandwidth + 1):
        weight = 1 - lag / (bandwidth + 1)
        variance += 2 * weight * (centered[lag:] @ centered[:-lag])
    cumulative = np.cumsum(centered)
    return (cumulative @ cumulative) / (size * variance)


def _season(values: np.ndarray) -> int | None:
    """Proposes a recurring peak with at least three observed cycles."""
    size = len(values)
    if size < 8:
        return None
    residual = scipy.signal.detrend(values)
    if np.max(np.abs(residual)) <= 1e-10:
        return None
    covariance = scipy.signal.correlate(residual, residual, mode="full")[
        size - 1 :
    ]
    peaks = scipy.signal.find_peaks(covariance, height=0.5 * covariance[0])[0]
    candidates = peaks[(peaks >= 2) & (peaks <= size // 3)]
    if candidates.size == 0:
        return None
    return int(candidates[covariance[candidates].argmax()])


def _strength(values: np.ndarray, period: int) -> float:
    """Estimates seasonal strength using centered moving-average detrending."""
    # For an even period, average neighboring filters to center on a date.
    weights = np.full(period, 1 / period)
    if period % 2 == 0:
        weights = np.convolve(weights, [0.5, 0.5])
    trend = scipy.signal.convolve(values, weights, mode="valid")
    trim = period // 2
    residual = values[trim:-trim] - trend
    if np.ptp(residual) <= 1e-10:
        return 0.0
    phases = np.arange(len(residual)) % period
    means = np.bincount(phases, weights=residual) / np.bincount(phases)
    return 1 - np.var(residual - means[phases]) / np.var(residual)


def _limit(value: int, name: str) -> int:
    """Accepts nonnegative difference counts, including zero to disable."""
    if (
        isinstance(value, (int, np.integer))
        and not isinstance(value, (bool, np.timedelta64))
        and value >= 0
    ):
        return int(value)
    raise ValueError(f"{name} must be a nonnegative integer")


def spans(season: int) -> list[int]:
    """Returns up to eight distances from one step to a whole season."""
    distances = np.linspace(1, season, min(season, 8)).astype(int)
    return np.unique(distances).tolist()


def automatic(values: np.ndarray, season: int | None) -> tuple[int, ...]:
    """Picks one lag, or none if its changes vary over half as much.

    The season wins if last season's value is closer than the latest one is
    on average over a season ahead. A wandering level then gets lag one.
    """
    size = len(values)
    if size < 8:
        return ()

    def distance(lag):
        return np.mean((values[lag:] - values[:-lag]) ** 2)

    lag = 1
    if season and season > 1 and size >= max(8, 3 * season):
        drift = np.mean([distance(step) for step in spans(season)])
        if distance(season) < drift:
            lag = season
    change = values[lag:] - values[:-lag]
    return (lag,) if np.var(change) < 0.5 * np.var(values) else ()


@dataclasses.dataclass(frozen=True)
class Selector:
    """Applies a seasonal strength rule followed by KPSS tests at 5%."""

    season_length: int | str | None
    max_diffs: int
    max_seasonal_diffs: int

    def __post_init__(self) -> None:
        """Checks all options once, before processing any series."""
        if self.season_length is not None and not (
            isinstance(self.season_length, str) and self.season_length == "auto"
        ):
            _validation.positive(self.season_length, "season_length")
        _limit(self.max_diffs, "max_diffs")
        _limit(self.max_seasonal_diffs, "max_seasonal_diffs")

    def choose(self, values: np.ndarray) -> tuple[int, ...]:
        """Returns the ordered lags, stopping at a constant or short history."""
        values = values / (np.max(np.abs(values)) or 1.0)
        values = (values - values[0]) / (np.ptp(values) or 1.0)
        period = self.season_length
        if period == "auto":
            period = _season(values)
        order = []
        if period and period > 1:
            period = int(period)
            for _ in range(self.max_seasonal_diffs):
                if len(values) < max(8, 3 * period):
                    break
                if _strength(values, period) <= 0.64:
                    break
                order.append(period)
                values = values[period:] - values[:-period]
        for _ in range(self.max_diffs):
            if len(values) < 8 or np.ptp(values) <= 1e-10:
                break
            if kpss(values) <= 0.463:
                break
            order.append(1)
            values = np.diff(values)
        return tuple(order)


def difference_orders(
    data: DataSource,
    *,
    freq: str = "D",
    season_length: int | str | None = None,
    max_diffs: int = 2,
    max_seasonal_diffs: int = 1,
) -> pd.DataFrame:
    """Inspects the differences selected for each training series.

    Args:
        data: Contiguous histories ending together with all y values released
            before the next origin. Pass training rows only.
        freq: A pandas frequency shared by all series.
        season_length: A period in observations, "auto" to detect a peak
            in detrended autocorrelation, or None to skip seasonal checks.
        max_diffs: Maximum number of first differences selected by KPSS.
        max_seasonal_diffs: Maximum seasonal differences per series.

    Returns:
        A table with unique_id, lags in application order, d (ordinary
        differencing count), D (seasonal count) and remaining rows.
    """
    selector = Selector(season_length, max_diffs, max_seasonal_diffs)
    frame = _ragged.Schema(freq, (), (), (), ()).history(data)
    rows = []
    for key, group in frame.groupby("unique_id", sort=False):
        lags = selector.choose(group["y"].to_numpy(dtype=float))
        count = lags.count(1)
        rows.append(
            (key, lags, count, len(lags) - count, len(group) - sum(lags))
        )
    return pd.DataFrame(rows, columns=["unique_id", "lags", "d", "D", "rows"])
