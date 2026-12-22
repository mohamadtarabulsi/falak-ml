# SPDX-License-Identifier: SUL-1.0
"""Trading-time arithmetic on a short session between two closures."""

import datetime
import decimal

import pytest

from falak_ml.conformal import quantile_levels
from falak_ml.coverage import level_coverage
from falak_ml.coverage import sessions

_UTC = datetime.timezone.utc
_LEVELS = quantile_levels.QUANTILE_LEVELS
_WEDNESDAY = sessions.Session(
    datetime.datetime(2024, 11, 27, 14, 30, tzinfo=_UTC),
    datetime.datetime(2024, 11, 27, 21, tzinfo=_UTC),
)
_FRIDAY = sessions.Session(
    datetime.datetime(2024, 11, 29, 14, 30, tzinfo=_UTC),
    datetime.datetime(2024, 11, 29, 18, tzinfo=_UTC),
)
_MONDAY = sessions.Session(
    datetime.datetime(2024, 12, 2, 14, 30, tzinfo=_UTC),
    datetime.datetime(2024, 12, 2, 21, tzinfo=_UTC),
)
_CALENDAR = (_WEDNESDAY, _FRIDAY, _MONDAY)


def _grid() -> dict[decimal.Decimal, decimal.Decimal]:
    """Returns quantiles of the uniform distribution on [0, 1]."""
    return {level: level for level in _LEVELS}


def _fraction(share: int) -> datetime.datetime:
    """Advances from Friday's open in quarter-session steps."""
    quarter = (_FRIDAY.end - _FRIDAY.start) / 4
    return _FRIDAY.start + share * quarter


def test_whole_and_partial_sessions_exclude_closures() -> None:
    """A complete short day contributes one and closed hours contribute zero."""
    assert sessions.session_count(_CALENDAR, _WEDNESDAY.start, _MONDAY.end) == 3
    assert sessions.session_count(_CALENDAR, _FRIDAY.start, _FRIDAY.end) == 1
    assert sessions.session_count(_CALENDAR, _WEDNESDAY.end, _FRIDAY.start) == 0
    assert sessions.session_count(_CALENDAR, _FRIDAY.end, _MONDAY.start) == 0
    eastern = datetime.timezone(datetime.timedelta(hours=-5))
    noon = datetime.datetime(2024, 11, 29, 12, tzinfo=eastern)
    assert sessions.session_count(_CALENDAR, noon, _MONDAY.end) == (
        decimal.Decimal(1) + decimal.Decimal(2) / 7
    )


def test_short_day_can_change_thinning_stride() -> None:
    """Uses a two-session stride for 290 minutes split across two days."""
    start = _FRIDAY.start + datetime.timedelta(minutes=70)
    end = _MONDAY.start + datetime.timedelta(minutes=150)
    horizon = sessions.session_count(_CALENDAR, start, end)
    assert 1 < horizon < 2
    result = level_coverage.evaluate(
        [_LEVELS[1], _LEVELS[-1], _LEVELS[-2]],
        [_grid()] * 3,
        [session.end.date() for session in _CALENDAR],
        horizon_sessions=horizon,
        minimum_ess=2,
    )
    assert result.periods == result.rows == result.band.effective_hits == 2


def test_quarter_session_scales_location_and_spread_differently() -> None:
    """Shortening time to a quarter halves only the residuals."""
    grid = _grid()
    early = sessions.rescale_early_close(
        grid,
        _CALENDAR,
        start=_FRIDAY.start,
        exit_time=_fraction(1),
        horizon=_FRIDAY.end,
    )
    assert early[_LEVELS[3]] == decimal.Decimal("0.125")
    assert quantile_levels.central_band(early) == (
        decimal.Decimal("-0.10"),
        decimal.Decimal("0.35"),
    )
    assert grid == _grid()


def test_nonuniform_variance_is_normalized_over_horizon() -> None:
    """An uneven variance profile changes residuals independently of drift."""
    early = sessions.rescale_early_close(
        _grid(),
        _CALENDAR,
        start=_FRIDAY.start,
        exit_time=_fraction(1),
        horizon=_fraction(2),
        profile=lambda share: share**2,
    )
    # Half of the forecast duration covers one quarter of its variance.
    assert early[_LEVELS[3]] == decimal.Decimal("0.25")
    assert quantile_levels.central_band(early) == (
        decimal.Decimal("0.025"),
        decimal.Decimal("0.475"),
    )


def test_closed_gap_at_end_preserves_entire_grid() -> None:
    """Exiting before closed hours does not shorten the trading horizon."""
    grid = _grid()
    result = sessions.rescale_early_close(
        grid,
        _CALENDAR,
        start=_FRIDAY.start,
        exit_time=_FRIDAY.end,
        horizon=_MONDAY.start,
    )
    assert result == grid
    assert result is not grid


def test_incomplete_naive_or_overlapping_calendars_raise() -> None:
    """Invalid calendar inputs make the exposure undefined."""
    for calendar in (
        (),
        (_FRIDAY,),
        (_WEDNESDAY, _FRIDAY, _FRIDAY, _MONDAY),
        (_WEDNESDAY, _MONDAY, _FRIDAY, _MONDAY),
    ):
        with pytest.raises(ValueError):
            sessions.session_count(calendar, _WEDNESDAY.start, _MONDAY.end)
    with pytest.raises(ValueError):
        sessions.Session(_FRIDAY.start.replace(tzinfo=None), _FRIDAY.end)
    with pytest.raises(ValueError):
        sessions.Session(_FRIDAY.end, _FRIDAY.end)
    with pytest.raises(ValueError):
        sessions.session_count(_CALENDAR, _FRIDAY.end, _FRIDAY.start)


def test_exit_must_have_positive_exposure_within_horizon() -> None:
    """Closed periods alone and late exits cannot define an early close."""
    for exit_time in (_FRIDAY.start, _MONDAY.start):
        with pytest.raises(ValueError):
            sessions.rescale_early_close(
                _grid(),
                _CALENDAR,
                start=_WEDNESDAY.end,
                exit_time=exit_time,
                horizon=_FRIDAY.end,
            )


def test_profile_must_increase_from_zero_to_one() -> None:
    """Rejects invalid endpoints, nonfinite and decreasing variance mass."""
    for curve in (
        lambda share: share + 1,
        lambda share: share / 2,
        lambda share: share if share in (0, 1) else 1 - share,
        lambda _: decimal.Decimal("NaN"),
    ):
        with pytest.raises(ValueError):
            sessions.session_count(
                _CALENDAR, _fraction(1), _fraction(3), profile=curve
            )


def test_log_scale_and_domain() -> None:
    """Only finite returns above total loss admit a log transformation."""
    assert sessions.log_return(decimal.Decimal(0)) == 0
    assert (
        sessions.log_return(decimal.Decimal("-0.5")) == -decimal.Decimal(2).ln()
    )
    for raw in ("-1", "-1.01", "NaN", "Infinity"):
        with pytest.raises(ValueError):
            sessions.log_return(decimal.Decimal(raw))


@pytest.mark.parametrize(("days", "minutes"), [(5, 8), (20, 2)])
def test_exact_whole_sessions(days: int, minutes: int) -> None:
    """Equal intraday offsets cancel without changing a ceiling by one.

    Args:
        days: Whole sessions between the two timestamps.
        minutes: Offset from the open at both endpoints.
    """
    calendar = tuple(
        sessions.Session(
            _MONDAY.start + datetime.timedelta(days=offset),
            _MONDAY.end + datetime.timedelta(days=offset),
        )
        for offset in range(days + 1)
    )
    start = calendar[0].start + datetime.timedelta(minutes=minutes)
    end = calendar[-1].start + datetime.timedelta(minutes=minutes)
    assert sessions.session_count(calendar, start, end) == days
    end += datetime.timedelta(microseconds=1)
    assert sessions.session_count(calendar, start, end) > days
