# SPDX-License-Identifier: SUL-1.0
"""Persistence, concurrency and failure recovery of local claims."""

from concurrent import futures
import datetime
import pathlib
import sqlite3
import subprocess
import sys
import threading
from unittest import mock

import pytest

from falak_ml import lockbox
from falak_ml.lockbox import local

_START = datetime.date(2024, 1, 1)
_END = datetime.date(2024, 2, 1)
_FIRST = datetime.date(2024, 3, 1)
_LAST = datetime.date(2024, 3, 31)
_DAY = datetime.timedelta(days=1)
_SPEC = lockbox.LockboxSpec(_START, _END, _FIRST, _LAST)


def test_inclusive_overlaps_stay_reserved_on_reopen(
    tmp_path: pathlib.Path,
) -> None:
    """Both endpoints are protected, while adjacent days remain free.

    Args:
        tmp_path: Fresh directory for a persistent store.
    """
    path = tmp_path / "claims.sqlite"
    assert local.LocalClaims(path)(_FIRST, _LAST)
    reopened = local.LocalClaims(path)
    for start, end in (
        (_FIRST, _LAST),
        (_FIRST - _DAY, _FIRST),
        (_LAST, _LAST + _DAY),
        (_FIRST + _DAY, _LAST - _DAY),
        (_FIRST - _DAY, _LAST + _DAY),
    ):
        assert not reopened(start, end)
    assert reopened(_FIRST - _DAY, _FIRST - _DAY)
    assert reopened(_LAST + _DAY, _LAST + _DAY)


def test_one_winner_in_race_for_overlapping_dates(
    tmp_path: pathlib.Path,
) -> None:
    """Independent connections attempt overlapping claims simultaneously.

    Args:
        tmp_path: Fresh directory shared by all workers.
    """
    path = tmp_path / "claims.sqlite"
    ready = threading.Barrier(8, timeout=10)
    evaluate = mock.Mock(return_value=True)

    def attempt(offset: int) -> bool:
        """Shifts each worker's window by a different number of days."""
        spec = lockbox.LockboxSpec(
            _START, _END, _FIRST + offset * _DAY, _LAST + offset * _DAY
        )
        store = local.LocalClaims(path)
        ready.wait()
        try:
            return lockbox.evaluate_once(spec, claim=store, evaluate=evaluate)
        except lockbox.LockboxAlreadyOpened:
            return False

    with futures.ThreadPoolExecutor(max_workers=ready.parties) as pool:
        winners = list(pool.map(attempt, range(ready.parties)))
    assert sum(winners) == 1
    offset = winners.index(True)
    evaluate.assert_called_once_with(
        _FIRST + offset * _DAY, _LAST + offset * _DAY
    )


def test_evaluation_error_spends_the_claim(tmp_path: pathlib.Path) -> None:
    """An error after reading cannot allow a retry.

    Args:
        tmp_path: Fresh directory for a persistent store.
    """
    path = tmp_path / "claims.sqlite"
    evaluate = mock.Mock(side_effect=RuntimeError("scoring failed"))
    with pytest.raises(RuntimeError, match="scoring failed"):
        lockbox.evaluate_once(
            _SPEC, claim=local.LocalClaims(path), evaluate=evaluate
        )
    with pytest.raises(lockbox.LockboxAlreadyOpened):
        lockbox.evaluate_once(
            _SPEC, claim=local.LocalClaims(path), evaluate=evaluate
        )
    evaluate.assert_called_once_with(_FIRST, _LAST)


def test_process_exit_during_evaluation_spends_the_claim(
    tmp_path: pathlib.Path,
) -> None:
    """Checks persistence after abrupt exit without cleanup handlers.

    Args:
        tmp_path: Shared directory for the child and supervising processes.
    """
    path = tmp_path / "claims.sqlite"
    program = """
import datetime
import os
import pathlib
import sys

from falak_ml import lockbox
from falak_ml.lockbox import local

claim = local.LocalClaims(pathlib.Path(sys.argv[1]))
spec = lockbox.LockboxSpec(*map(datetime.date.fromisoformat, sys.argv[2:]))
lockbox.evaluate_once(spec, claim=claim, evaluate=lambda *_: os._exit(23))
"""
    dates = [_START, _END, _FIRST, _LAST]
    result = subprocess.run(
        [sys.executable, "-c", program, str(path), *map(str, dates)],
        check=False,
        timeout=20,
    )
    assert result.returncode == 23
    assert not local.LocalClaims(path)(_FIRST, _LAST)


def test_a_store_is_the_same_as_text_or_path(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A store named as text or from its own folder keeps its claims.

    Args:
        tmp_path: Fresh directory for a persistent store.
        monkeypatch: Changes the current folder.
    """
    path = tmp_path / "claims.sqlite"
    monkeypatch.chdir(tmp_path)
    relative = local.LocalClaims("claims.sqlite")
    monkeypatch.chdir(tmp_path.parent)
    assert relative(_FIRST, _LAST)
    assert not local.LocalClaims(str(path))(_FIRST, _LAST)
    assert not local.LocalClaims(path)(_FIRST, _LAST)


def test_a_missing_folder_is_named(tmp_path: pathlib.Path) -> None:
    """A mistyped folder gives no new store and spends no dates.

    Args:
        tmp_path: Fresh directory without the folder.
    """
    folder = tmp_path / "typo"
    claim = local.LocalClaims(folder / "claims.sqlite")
    with pytest.raises(sqlite3.Error, match="No folder .*typo for the claim"):
        claim(_FIRST, _LAST)
    assert not folder.exists()
    folder.mkdir()
    assert claim(_FIRST, _LAST)


def test_malformed_claims_cannot_spend_dates(tmp_path: pathlib.Path) -> None:
    """Invalid bounds must fail before any claim is recorded.

    Args:
        tmp_path: Fresh directory for a persistent store.
    """
    claim = local.LocalClaims(tmp_path / "claims.sqlite")
    with pytest.raises(ValueError):
        claim(_LAST, _FIRST)
    with pytest.raises(ValueError):
        claim(datetime.datetime(2024, 3, 1), _LAST)
    assert claim(_FIRST, _LAST)
