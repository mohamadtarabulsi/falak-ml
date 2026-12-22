# SPDX-License-Identifier: SUL-1.0
"""Generate repeatable panel experiments with a separate test horizon."""

import dataclasses
import numbers

import numpy as np
import pandas as pd

from falak_ml.forecast._validation import positive
from falak_ml.forecast.panel import _calendar, _timestamps


@dataclasses.dataclass(frozen=True, eq=False)
class SimulatedPanel:
    """Model inputs and withheld observations from a panel simulation.

    Attributes:
        frame: History followed by blank targets and any future covariates.
        truth: Withheld actuals, releases, conditional means and standard
            deviations at the final origin. Join forecasts on unique_id, ds.
        known: Numeric schedule columns to supply to forecast.run.
        freq: Pandas frequency of the panel.
        horizon: Number of future dates per series.
    """

    frame: pd.DataFrame
    truth: pd.DataFrame
    known: tuple[str, ...]
    freq: str
    horizon: int


def _real(value: float, name: str) -> float:
    """Reject booleans, time units and out-of-range numeric parameters."""
    if isinstance(value, numbers.Real) and not isinstance(
        value, (bool, np.timedelta64)
    ):
        try:
            if np.isfinite(float(value)):
                return float(value)
        except OverflowError:
            pass
    raise ValueError(f"{name} must be finite and real")


def _stream(seed: int, *key: int) -> np.random.Generator:
    """Keep the noise and schedule independent of panel size and horizon."""
    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=key))


@dataclasses.dataclass(frozen=True)
class _Process:
    """Parameters for the deterministic signal and correlated disturbances."""

    level: float
    slope: float
    amplitude: float
    period: int
    promotion: float
    phi: float
    sigma: float
    shared: float
    seed: int

    def sample(
        self,
        index: int,
        dates: pd.DatetimeIndex,
        length: int,
        common: np.ndarray,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Generate a series with a distinct phase and promotion calendar."""
        size = len(common)
        steps = np.arange(size)
        phase = (steps + index) % self.period
        signal = (
            self.level
            + self.slope * steps
            + self.amplitude * np.cos(2 * np.pi * phase / self.period)
        )
        frame = pd.DataFrame(
            {"unique_id": f"series_{index+1:06d}", "ds": dates[:-1]}
        )
        if self.promotion:
            active = _stream(self.seed, 1, index).random(size) < 0.2
            frame["promotion"] = active.astype(float)
            frame["known_at"] = dates[0]
            signal += self.promotion * active

        noise = _stream(self.seed, 2, index).standard_normal(size)
        residual = self.sigma * (common + np.sqrt(1 - self.shared) * noise)
        for i in range(1, size):
            residual[i] += self.phi * residual[i - 1]
        frame["y"] = signal + residual
        frame["available_at"] = dates[1:] - pd.Timedelta(1, unit="ns")

        truth = frame.loc[length:, ["unique_id", "ds", "available_at"]].copy()
        truth["actual"] = frame.loc[length:, "y"]
        # Unknown innovations have conditional mean zero. Accumulating squared
        # impulse responses stays accurate even for phi close to one.
        weights = self.phi ** np.arange(size - length + 1)
        truth["conditional_mean"] = (
            signal[length:] + residual[length - 1] * weights[1:]
        )
        truth["conditional_std"] = self.sigma * np.sqrt(
            np.cumsum(weights[:-1] ** 2)
        )
        frame.loc[length:, "y"] = np.nan
        frame.loc[length:, "available_at"] = pd.NaT
        return frame, truth


def simulate_panel(
    length: int = 112,
    *,
    series: int = 3,
    horizon: int = 7,
    start: str | pd.Timestamp = "2024-01-01",
    freq: str = "D",
    level: float = 100,
    slope: float = 0.1,
    period: int = 7,
    amplitude: float = 10,
    promotion: float = 20,
    phi: float = 0.5,
    sigma: float = 2,
    shared: float = 0.25,
    seed: int = 0,
) -> SimulatedPanel:
    """Simulate correlated series with a known schedule and AR(1) errors.

    The mean signal is a linear trend plus a cosine and an optional
    promotion effect. Every series starts with a fresh innovation at
    step zero. The truth table includes each horizon's conditional mean
    and standard deviation given the observed history, promotion calendar
    and true parameters. Only pass the frame to a model.

    Args:
        length: Number of observed steps per series.
        series: Number of series, each shifted by one seasonal step.
        horizon: Number of additional steps to reserve for evaluation.
        start: First timestamp, interpreted in UTC.
        freq: Pandas frequency aligned to start.
        level: Intercept shared by all series.
        slope: Change per step in the trend.
        period: Number of steps in the seasonal cycle.
        amplitude: Coefficient of the cosine. Set zero for no seasonality.
        promotion: Additive effect for scheduled promotions, independently
            active on 20 percent of dates in expectation. Zero omits the
            schedule entirely.
        phi: Lag-one coefficient of the noise process, strictly within (-1, 1).
        sigma: Nonnegative innovation standard deviation.
        shared: Fraction of innovation variance shared across series, in [0, 1].
        seed: Nonnegative integer selecting independent random streams.

    Returns:
        A panel with withheld outcomes and a separate truth table.

    Raises:
        ValueError: Invalid calendar, counts, seed or process parameters.
    """
    length = positive(length, "length")
    series = positive(series, "series")
    horizon = positive(horizon, "horizon")
    if (
        not isinstance(seed, (int, np.integer))
        or isinstance(seed, (bool, np.timedelta64))
        or seed < 0
    ):
        raise ValueError("seed must be a nonnegative integer")
    process = _Process(
        _real(level, "level"),
        _real(slope, "slope"),
        _real(amplitude, "amplitude"),
        positive(period, "period"),
        _real(promotion, "promotion"),
        _real(phi, "phi"),
        _real(sigma, "sigma"),
        _real(shared, "shared"),
        int(seed),
    )
    if process.period > np.iinfo(np.int64).max:
        raise ValueError("period exceeds supported integer range")
    if (
        abs(process.phi) >= 1
        or process.sigma < 0
        or not 0 <= process.shared <= 1
    ):
        raise ValueError("Require |phi| < 1, sigma >= 0 and 0 <= shared <= 1")
    first = _timestamps(pd.Series([start], name="start", dtype=object)).iloc[0]
    dates = _calendar(first, length + horizon + 1, freq)
    draws = _stream(process.seed, 0).standard_normal(length + horizon)
    common = draws * np.sqrt(process.shared)
    try:
        with np.errstate(over="raise", invalid="raise"):
            samples = [
                process.sample(index, dates, length, common)
                for index in range(series)
            ]
    except (OverflowError, FloatingPointError) as error:
        raise ValueError("Simulation exceeds floating point range") from error
    frames, truths = zip(*samples)
    return SimulatedPanel(
        pd.concat(frames, ignore_index=True),
        pd.concat(truths, ignore_index=True),
        ("promotion",) if process.promotion else (),
        freq,
        horizon,
    )
