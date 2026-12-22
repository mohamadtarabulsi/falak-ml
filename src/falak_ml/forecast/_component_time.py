# SPDX-License-Identifier: SUL-1.0
"""Temporal operations with publication dates for all contributing values."""

from collections.abc import Callable
from typing import Self

import numpy as np
import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _component_window
from falak_ml.forecast._component_math import _release_grid
from falak_ml.forecast._validation import positive
from falak_ml.forecast.panel import _calendar

_Reducer = str | Callable[[np.ndarray], float]


def _shifted_dates(dates, periods, freq):
    """Moves a validated calendar without generating intervening dates."""
    offset = _frequencies.rule(freq)
    try:
        if isinstance(offset, pd.offsets.Tick):
            # Multiply as Python integers to catch overflow before conversion.
            delta = periods * int(offset.nanos)
            start = pd.Timestamp(dates[0].value + delta, unit="ns")
        else:
            # At nanosecond resolution even business hours span fewer steps.
            if abs(periods * offset.n) > 6_000_000:
                raise ValueError("Offset outside timestamp range")
            start = (dates[0] + periods * offset).as_unit("ns")
        shifted = _calendar(start, len(dates), freq)
        if periods and not (
            (shifted > dates).all() if periods > 0 else (shifted < dates).all()
        ):
            raise ValueError("Offset outside timestamp range")
        return shifted
    except (TypeError, OverflowError, ValueError) as error:
        raise ValueError("Shift outside supported calendar range") from error


class TimeMixin:
    """Transforms each path independently in chronological order."""

    def _timed(self, values, dates, releases):
        """Preserves component order, fixed attributes and paired paths."""
        return type(self)(
            values,
            dates=dates,
            components=self.components,
            available_at=releases,
            static=self.static,
        )

    def shift(self, periods: int = 1, *, freq: str | None = None) -> Self:
        """Shifts calendar labels without moving publication times earlier.

        Args:
            periods: Signed integer. A positive shift moves observations
                forward and a negative shift moves them backward.
            freq: Complete pandas frequency in UTC. If omitted, infer it
                from three or more dates. Missing releases default to the
                final nanosecond of the source period.

        Returns:
            An independent copy on the shifted calendar. Each release is
            the later of its source publication and the new timestamp.
        """
        if not isinstance(periods, (int, np.integer)) or isinstance(
            periods, (bool, np.timedelta64)
        ):
            raise ValueError("Expected integer periods")
        dates = self.dates
        if freq is None:
            freq = pd.infer_freq(dates) if len(dates) >= 3 else None
            if freq is None:
                raise ValueError("Supply freq for a complete regular calendar")
        source = _release_grid((self,), freq)
        shifted = _shifted_dates(dates, int(periods), freq)
        releases = np.maximum(source, shifted.to_numpy()[:, None])
        return self._timed(self._values, shifted, releases)

    def cumsum(self) -> Self:
        """Totals each path through each date, tracking delayed releases."""
        releases = self._available
        if releases is not None:
            releases = np.maximum.accumulate(releases, axis=0)
        with np.errstate(over="ignore", invalid="ignore"):
            values = np.cumsum(self._values, axis=0)
        return self._timed(values, self.dates, releases)

    def diff(self, n: int = 1, *, periods: int = 1) -> Self:
        """Differences each path n times against the row periods steps back.

        Positive counts refer to rows, including on an irregular calendar.
        Each pass removes the first periods rows and retains the latest
        publication of the two operands at each remaining cell.
        """
        order = positive(n, "n")
        lag = positive(periods, "periods")
        if order * lag >= self.shape[0]:
            raise ValueError("Expected more than n * periods rows")
        values, releases = self._values, self._available
        for _ in range(order):
            with np.errstate(over="ignore", invalid="ignore"):
                values = values[lag:] - values[:-lag]
            if releases is not None:
                releases = np.maximum(releases[lag:], releases[:-lag])
        return self._timed(values, self.dates[order * lag :], releases)

    def _window_source(self, include_current):
        """Slices before reduction so callbacks cannot observe excluded rows."""
        if not isinstance(include_current, bool):
            raise ValueError("Expected boolean include_current")
        if include_current:
            return self._values, self._available
        if len(self._values) < 2:
            raise ValueError(
                "Excluding the current row requires two or more dates"
            )
        releases = None if self._available is None else self._available[:-1]
        return self._values[:-1], releases

    def _from_windows(self, values, releases):
        """Aligns lagged results and releases with the destination calendar."""
        dates = self.dates[-len(values) :]
        if releases is not None:
            releases = np.maximum(releases, dates.to_numpy()[:, None])
        return self._timed(values, dates, releases)

    def rolling(
        self,
        window: int,
        method: _Reducer = "mean",
        *,
        min_periods: int | None = None,
        q: float | None = None,
        ddof: int | None = None,
        include_current: bool = True,
    ) -> Self:
        """Summarizes each path over trailing observations.

        Args:
            window: Maximum number of consecutive observations, even on an
                irregular calendar.
            method: One of mean, sum, min, max, median, quantile, std, var,
                skew or kurtosis. The last two require nonconstant windows.
                Alternatively pass a callable taking a read-only vector of
                observations in time order and returning one finite number.
            min_periods: First window size. Defaults to a full window.
            q: Probability in [0, 1] for a linearly interpolated quantile.
            ddof: Degrees of freedom adjustment for std or var. Defaults
                to zero and must be strictly below the first window size.
            include_current: If false, end at the previous observation.

        Returns:
            A copy starting at the first complete result. Each output takes
            the latest publication time in its component's trailing window.
        """
        values, releases = _component_window.trailing(
            *self._window_source(include_current),
            window,
            method,
            min_periods=min_periods,
            q=q,
            ddof=ddof,
        )
        return self._from_windows(values, releases)

    def expanding(
        self,
        method: _Reducer = "mean",
        *,
        min_periods: int = 1,
        q: float | None = None,
        ddof: int | None = None,
        include_current: bool = True,
    ) -> Self:
        """Reduces each prefix with the same methods and options as rolling.

        The first result uses min_periods observations. Every subsequent
        result adds one observation. If include_current is false, results
        are timestamped one row after the final included observation.
        """
        values, releases = _component_window.expanding(
            *self._window_source(include_current),
            method,
            min_periods=min_periods,
            q=q,
            ddof=ddof,
        )
        return self._from_windows(values, releases)

    def ewm(
        self,
        method: str = "mean",
        *,
        alpha: float | None = None,
        span: float | None = None,
        com: float | None = None,
        halflife: float | None = None,
        adjust: bool = True,
        bias: bool = False,
        min_periods: int | None = None,
        include_current: bool = True,
    ) -> Self:
        """Computes an exponentially weighted summary of each independent path.

        Args:
            method: One of mean, sum, std or var.
            alpha: Smoothing factor in (0, 1]. Specify one decay parameter.
            span: Alternative span in observations, at least one.
            com: Alternative nonnegative center of mass.
            halflife: Alternative positive half-life in observations.
            adjust: Normalize finite-history weights for a mean. False uses
                the recursive form instead. A sum requires True.
            bias: Use population weights for variance or standard deviation.
            min_periods: First prefix size. Defaults to two for corrected
                dispersion and one otherwise.
            include_current: If false, end at the previous observation.

        Returns:
            A copy starting at the first complete result. Each publication
            waits for the full contributing prefix, including delayed values.
        """
        values, releases = _component_window.exponential(
            *self._window_source(include_current),
            method,
            alpha=alpha,
            span=span,
            com=com,
            halflife=halflife,
            adjust=adjust,
            bias=bias,
            min_periods=min_periods,
        )
        return self._from_windows(values, releases)
