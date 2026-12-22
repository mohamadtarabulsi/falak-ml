# SPDX-License-Identifier: SUL-1.0
"""Research cutoffs, embargoes and single-use evaluation callbacks."""

import datetime
from unittest import mock

import pytest

from falak_ml import lockbox

_START = datetime.date(2024, 2, 28)
_CUTOFF = datetime.date(2024, 2, 29)
_FRIDAY = datetime.date(2024, 3, 1)
_MONDAY = datetime.date(2024, 3, 4)
_END = datetime.date(2024, 3, 31)
_SPEC = lockbox.LockboxSpec(_START, _CUTOFF, _MONDAY, _END)


def test_month_end_and_trading_session_embargo() -> None:
    """A weekend consumes no embargo sessions after a leap-day cutoff."""
    spec = lockbox.resolve_research_window(
        window_start=_START,
        window_end=_END,
        config=lockbox.LockboxConfig(
            months=1, embargo_sessions=1, minimum_days=2
        ),
        sessions=(_START, _CUTOFF, _FRIDAY, _MONDAY),
    )
    assert spec == _SPEC
    assert lockbox.enforce_research_end(_START, spec) == _START
    assert lockbox.enforce_research_end(_CUTOFF, spec) == _CUTOFF
    for day in (_START - datetime.timedelta(days=1), _FRIDAY, _MONDAY, _END):
        with pytest.raises(lockbox.LockboxViolation):
            lockbox.enforce_research_end(day, spec)


def test_february_clamps_and_zero_embargo_consumes_no_sessions() -> None:
    """Calendar subtraction across a year preserves the last possible day."""
    first = datetime.date(2023, 2, 28)
    next_day = datetime.date(2023, 3, 1)
    spec = lockbox.resolve_research_window(
        window_start=first,
        window_end=_CUTOFF,
        config=lockbox.LockboxConfig(months=12, embargo_sessions=0),
        sessions=(first, next_day, _START, _CUTOFF),
    )
    assert spec == lockbox.LockboxSpec(first, first, next_day, _CUTOFF)


def test_inadequate_history_and_bad_calendars_fail() -> None:
    """Research and evaluation must both contain usable sessions."""
    config = lockbox.LockboxConfig(1, 1, 2)
    for sessions in (
        (),
        (_START, _MONDAY),
        (_FRIDAY, _MONDAY),
        (_START, _FRIDAY, _FRIDAY, _MONDAY),
        (_START, _MONDAY, _FRIDAY),
        (_START, _FRIDAY, _END + datetime.timedelta(days=1)),
        (_START, _FRIDAY, datetime.datetime(2024, 3, 4, 12)),
    ):
        with pytest.raises(lockbox.LockboxViolation):
            lockbox.resolve_research_window(
                window_start=_START,
                window_end=_END,
                config=config,
                sessions=sessions,
            )
    with pytest.raises(lockbox.LockboxViolation):
        lockbox.resolve_research_window(
            window_start=_CUTOFF,
            window_end=_END,
            config=config,
            sessions=(_CUTOFF, _FRIDAY, _MONDAY),
        )


def test_invalid_lengths_and_dates_fail() -> None:
    """Rejects malformed configurations and overlapping date ranges."""
    for lengths in (
        (0, 0, 1),
        (1, -1, 1),
        (1, 0, 0),
        (1, True, 1),
        (1.5, 0, 1),
    ):
        with pytest.raises(lockbox.LockboxViolation):
            lockbox.LockboxConfig(*lengths)
    for bounds in (
        (_CUTOFF, _START, _MONDAY, _END),
        (_START, _CUTOFF, _CUTOFF, _END),
        (_START, _CUTOFF, _MONDAY, _FRIDAY),
        (_START, _CUTOFF, _MONDAY, datetime.datetime(2024, 3, 31)),
    ):
        with pytest.raises(lockbox.LockboxViolation):
            lockbox.LockboxSpec(*bounds)


def test_claim_precedes_evaluation_and_receives_same_bounds() -> None:
    """Access is granted once, for the exact dates that were claimed."""
    callbacks = mock.Mock()
    callbacks.claim.return_value = True
    callbacks.evaluate.return_value = "stored result"
    result = lockbox.evaluate_once(
        _SPEC, claim=callbacks.claim, evaluate=callbacks.evaluate
    )
    assert result == "stored result"
    assert callbacks.mock_calls == [
        mock.call.claim(_MONDAY, _END),
        mock.call.evaluate(_MONDAY, _END),
    ]


def test_unsuccessful_claim_never_reads() -> None:
    """Missing or ambiguous confirmation must keep the window closed."""
    evaluate = mock.Mock()
    refusal = "dates 2024-03-04 to 2024-03-31 were not granted"
    for reply in (False, None, 1, "yes"):
        with pytest.raises(lockbox.LockboxAlreadyOpened, match=refusal):
            lockbox.evaluate_once(
                _SPEC, claim=mock.Mock(return_value=reply), evaluate=evaluate
            )
    with pytest.raises(OSError, match="claim failed"):
        lockbox.evaluate_once(
            _SPEC,
            claim=mock.Mock(side_effect=OSError("claim failed")),
            evaluate=evaluate,
        )
    evaluate.assert_not_called()
