# SPDX-License-Identifier: SUL-1.0
"""Trading-time arithmetic using caller-supplied market sessions."""

import collections.abc
import dataclasses
import datetime
import decimal

from falak_ml.conformal import quantile_levels

Profile = collections.abc.Callable[[decimal.Decimal], decimal.Decimal]
_ONE = decimal.Decimal(1)


def _utc(stamp: datetime.datetime) -> datetime.datetime:
    if stamp.utcoffset() is None:
        raise ValueError("Timestamps must be timezone-aware")
    return stamp.astimezone(datetime.timezone.utc)


@dataclasses.dataclass(frozen=True)
class Session:
    """A single trading day, bounded by aware opening and closing timestamps.

    Attributes:
        start: First instant of the session.
        end: Closing instant, which can vary from day to day.

    Raises:
        ValueError: A timestamp is naive or the duration is nonpositive.
    """

    start: datetime.datetime
    end: datetime.datetime

    def __post_init__(self) -> None:
        if _utc(self.start) >= _utc(self.end):
            raise ValueError("Session must have positive duration")


def _fraction(session: Session, when: datetime.datetime) -> decimal.Decimal:
    """Returns the fraction elapsed at a UTC instant, clipped to [0, 1]."""
    start, end = _utc(session.start), _utc(session.end)
    elapsed = min(max(when, start), end) - start
    unit = datetime.timedelta(microseconds=1)
    return decimal.Decimal(elapsed // unit) / ((end - start) // unit)


def session_count(
    sessions: collections.abc.Sequence[Session],
    start: datetime.datetime,
    end: datetime.datetime,
    *,
    profile: Profile | None = None,
) -> decimal.Decimal:
    """Sums fractions of actual sessions between two instants.

    A full session counts as one even on a short day. Gaps count as
    closures, so the caller must supply every open session in the window.

    Args:
        sessions: Ordered, disjoint sessions spanning the window.
        start: Timezone-aware beginning of the exposure.
        end: Timezone-aware end of the exposure.
        profile: Optional cumulative variance share by session fraction.
            The same nondecreasing curve from zero to one applies each day.
            Only the endpoints and queried fractions are checked.

    Returns:
        Exposure in session units. Closed hours contribute zero.

    Raises:
        ValueError: Invalid times, calendar, profile or missing outer bounds.
    """
    start, end = _utc(start), _utc(end)
    if (
        not sessions
        or start > end
        or start < _utc(sessions[0].start)
        or end > _utc(sessions[-1].end)
    ):
        raise ValueError("Calendar must cover the entire ordered window")
    previous = _utc(sessions[0].start)
    # Carry guard digits while adding partial sessions. A tiny rounding
    # excess above an integer would add a full day to ceil(total).
    with decimal.localcontext() as context:
        context.prec += 12
        total = decimal.Decimal(0)
        for session in sessions:
            if _utc(session.start) < previous:
                raise ValueError("Sessions must be ordered and disjoint")
            previous = _utc(session.end)
            left = _fraction(session, start)
            right = _fraction(session, end)
            if profile is not None:
                left, right = _variance(profile, left, right)
            total += right - left
    return +total


def _variance(
    profile: Profile, left: decimal.Decimal, right: decimal.Decimal
) -> tuple[decimal.Decimal, decimal.Decimal]:
    """Checks the sampled profile and returns the two variance shares."""
    values = (
        profile(decimal.Decimal(0)),
        profile(left),
        profile(right),
        profile(_ONE),
    )
    if (
        not all(value.is_finite() for value in values)
        or values[0] != 0
        or values[-1] != 1
        or tuple(sorted(values)) != values
    ):
        raise ValueError("Invalid cumulative variance function")
    return values[1], values[2]


def rescale_early_close(
    grid: quantile_levels.Grid,
    sessions: collections.abc.Sequence[Session],
    *,
    start: datetime.datetime,
    exit_time: datetime.datetime,
    horizon: datetime.datetime,
    profile: Profile | None = None,
) -> dict[decimal.Decimal, decimal.Decimal]:
    """Scales median drift by time and residuals by root variance share.

    Assumes a constant median drift per session and a stable shape for
    standardized returns. By default variance accrues at a constant rate
    in session time. A profile changes only the spread around the median.
    All three timestamps must be timezone-aware.

    Args:
        grid: Full-horizon log-return quantiles.
        sessions: Ordered calendar covering the horizon.
        start: Forecast time.
        exit_time: Actual end after positive trading time, by the horizon.
        horizon: Scheduled end.
        profile: Optional normalized cumulative intraday variance curve.

    Returns:
        A fresh grid for the held exposure. A full exposure returns a copy
        of the original grid without evaluating the profile.

    Raises:
        ValueError: Invalid grid, calendar or exposure.
    """
    quantile_levels.central_band(grid)
    if _utc(exit_time) > _utc(horizon):
        raise ValueError("Exit exceeds forecast horizon")
    held = session_count(sessions, start, exit_time)
    full = session_count(sessions, start, horizon)
    if not held:
        raise ValueError("Empty exposure")
    if held == full:
        return dict(grid)
    drift = held / full
    variance = drift
    if profile is not None:
        mass = session_count(sessions, start, exit_time, profile=profile)
        total = session_count(sessions, start, horizon, profile=profile)
        if not 0 < mass <= total:
            raise ValueError("Invalid variance mass for exposure")
        variance = mass / total
    median = grid[decimal.Decimal("0.5")]
    return {
        level: median * drift + (value - median) * variance.sqrt()
        for level, value in grid.items()
    }


def log_return(simple_return: decimal.Decimal) -> decimal.Decimal:
    """Transforms a simple return to the forecast's log scale.

    Args:
        simple_return: Fractional change in value.

    Returns:
        The natural logarithm of the gross return, ln(1 + simple_return).

    Raises:
        ValueError: A nonfinite change or nonpositive ending value.
    """
    if not simple_return.is_finite() or simple_return <= -1:
        raise ValueError("A finite return above -1 is required")
    return (_ONE + simple_return).ln()
