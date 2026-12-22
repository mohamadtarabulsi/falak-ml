# SPDX-License-Identifier: SUL-1.0
"""Reserves a final out-of-sample window and consumes one durable claim."""

import calendar
from collections import abc
import dataclasses
import datetime
import typing

_Result = typing.TypeVar("_Result")
Claim = abc.Callable[[datetime.date, datetime.date], bool]


class LockboxViolation(ValueError):
    """The research request would compromise the reserved sample."""


class LockboxAlreadyOpened(LockboxViolation):
    """A prior evaluation has spent all or part of the window."""


@dataclasses.dataclass(frozen=True)
class LockboxConfig:
    """Explicit calendar and research requirements.

    Attributes:
        months: Positive calendar months to subtract from the end date.
        embargo_sessions: Full trading sessions skipped after research.
        minimum_days: Minimum calendar days for research, inclusive.
    """

    months: int
    embargo_sessions: int
    minimum_days: int = 1

    def __post_init__(self) -> None:
        fields = (self.months, self.embargo_sessions, self.minimum_days)
        if any(
            not isinstance(value, int) or isinstance(value, bool)
            for value in fields
        ):
            raise LockboxViolation("Use integer calendar lengths")
        if (
            self.months < 1
            or self.embargo_sessions < 0
            or self.minimum_days < 1
        ):
            raise LockboxViolation("Invalid reservation lengths")


@dataclasses.dataclass(frozen=True)
class LockboxSpec:
    """Closed calendar ranges separated by an optional embargo.

    Attributes:
        research_start: Earliest research date.
        research_end: Last permissible label resolution date for research.
        reserved_start: First tradable date after the embargo.
        data_end: Last available evaluation date.
    """

    research_start: datetime.date
    research_end: datetime.date
    reserved_start: datetime.date
    data_end: datetime.date

    def __post_init__(self) -> None:
        _check_dates(dataclasses.astuple(self))
        if not (
            self.research_start
            <= self.research_end
            < self.reserved_start
            <= self.data_end
        ):
            raise LockboxViolation("Invalid or overlapping date ranges")


def _check_dates(values: abc.Iterable[datetime.date]) -> None:
    if any(
        (
            not isinstance(value, datetime.date)
            or isinstance(value, datetime.datetime)
        )
        for value in values
    ):
        raise LockboxViolation("Use calendar dates without times")


def _subtract_months(end: datetime.date, months: int) -> datetime.date:
    year, offset = divmod(end.year * 12 + end.month - 1 - months, 12)
    if year < 1:
        raise LockboxViolation("Reservation precedes the available calendar")
    last_day = calendar.monthrange(year, offset + 1)[1]
    return datetime.date(year, offset + 1, min(end.day, last_day))


def resolve_research_window(
    *,
    window_start: datetime.date,
    window_end: datetime.date,
    config: LockboxConfig,
    sessions: abc.Sequence[datetime.date],
) -> LockboxSpec:
    """Finds the inclusive research cutoff and first evaluation session.

    Subtract the configured months from the end date, clamping to the last
    day of shorter months. The embargo consumes sessions strictly after
    that cutoff, inside the reserved span.

    Args:
        window_start: First research date.
        window_end: Inclusive end of data.
        config: Reservation requirements.
        sessions: Complete ordered trading calendar for the requested dates.
            Omit holidays and closures.

    Returns:
        Disjoint research and evaluation ranges.

    Raises:
        LockboxViolation: Invalid dates or insufficient research or test data.
    """
    _check_dates((window_start, window_end))
    _check_dates(sessions)
    if list(sessions) != sorted(set(sessions)):
        raise LockboxViolation("Sessions must be unique and ordered")
    cutoff = _subtract_months(window_end, config.months)
    if (cutoff - window_start).days + 1 < config.minimum_days or not any(
        window_start <= date <= cutoff for date in sessions
    ):
        raise LockboxViolation("Insufficient research history")
    reserved = [date for date in sessions if cutoff < date <= window_end]
    if len(reserved) <= config.embargo_sessions:
        raise LockboxViolation("No sessions remain after the embargo")
    return LockboxSpec(
        window_start, cutoff, reserved[config.embargo_sessions], window_end
    )


def enforce_research_end(
    requested_end: datetime.date, spec: LockboxSpec
) -> datetime.date:
    """Checks the latest time any research label or feature became known.

    Args:
        requested_end: Last date touched, including outcome resolution.
        spec: Resolved ranges.

    Returns:
        The unchanged date on success.

    Raises:
        LockboxViolation: Requested data falls outside the research window.
    """
    _check_dates((requested_end,))
    if not spec.research_start <= requested_end <= spec.research_end:
        raise LockboxViolation("Outside the permitted research window")
    return requested_end


def evaluate_once(
    spec: LockboxSpec,
    *,
    claim: Claim,
    evaluate: abc.Callable[[datetime.date, datetime.date], _Result],
) -> _Result:
    """Consumes one evaluation even if reading or scoring later fails.

    Both callbacks receive inclusive dates. Exceptions from either
    callback propagate. A committed claim survives a scoring failure.

    Args:
        spec: Ranges decided before model selection.
        claim: Atomically persist this inclusive range unless it overlaps any
            earlier claim. Return True only after commit. Share one claim
            store across all runs for the same data.
        evaluate: Read and score the inclusive reserved range upon success.

    Returns:
        The result of the evaluation callback.

    Raises:
        LockboxAlreadyOpened: The claim did not return True.
    """
    if claim(spec.reserved_start, spec.data_end) is not True:
        # Only the claim callback knows the reason.
        raise LockboxAlreadyOpened(
            f"The dates {spec.reserved_start} to {spec.data_end} were not "
            "granted. An earlier evaluation may have used some of them. "
            "Reserve later dates"
        )
    return evaluate(spec.reserved_start, spec.data_end)
