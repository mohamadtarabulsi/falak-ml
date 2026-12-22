# SPDX-License-Identifier: SUL-1.0
"""Run slow, independent steps on small data in several processes.

A small tree model or an exponential smoothing search keeps one processor
busy, whatever its number of threads. Separate processes use the others. Each
step runs the same code on the same rows, so the results do not change.
"""

from collections import abc
from concurrent.futures import process
import contextlib
import dataclasses
import math
import multiprocessing
import pickle
import time
from typing import Any
import warnings

import joblib
import threadpoolctl

from falak_ml.forecast import _processors

# Seconds of work that repay starting the processes or using waiting ones.
_COLD = 6.0
_WARM = 1.0
# Unused processes stop after this many seconds.
_IDLE = 60
_LAST = {"used": -math.inf}


@dataclasses.dataclass(frozen=True)
class Plan:
    """Independent calls and the step that joins their results in order.

    A plan names its number of past dates if one call covers only some of the
    series at a date.
    """

    calls: list[abc.Callable[[], Any]]
    finish: abc.Callable[[list], Any]
    dates: int | None = None

    def run(self) -> Any:
        """Makes all calls in this process."""
        return self.finish([call() for call in self.calls])


@dataclasses.dataclass(frozen=True)
class _Outcome:
    """What a process sends back, or an empty result after an error."""

    seconds: float
    result: Any = None
    raised: list[tuple] = dataclasses.field(default_factory=list)


def processes() -> int:
    """Returns how many processes this fit may use.

    A joblib.parallel_config set by the caller takes priority. A process that
    was itself started by a parallel program starts no others.
    """
    if multiprocessing.parent_process() is not None:
        return 1
    _, jobs = joblib.parallel.get_active_backend()
    return 1 if jobs is None else joblib.effective_n_jobs(jobs)


def _attempt(call: abc.Callable[[], Any]) -> _Outcome:
    """Makes one call on one processor and collects its warnings."""
    start = time.perf_counter()
    try:
        with (
            threadpoolctl.threadpool_limits(1),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            result = call()
    except Exception:  # pylint: disable=broad-exception-caught
        # The caller repeats this call and raises the error in its context.
        return _Outcome(time.perf_counter() - start)
    raised = [(w.message, w.category, w.filename, w.lineno) for w in caught]
    return _Outcome(time.perf_counter() - start, result, raised)


class Ahead:
    """Makes calls in other processes while this one keeps working."""

    def __init__(self, calls: list[abc.Callable[[], Any]], count: int):
        self._calls = calls
        self._next = 0
        self._parallel = joblib.Parallel(
            count,
            backend="loky",
            return_as="generator",
            max_nbytes=None,
            idle_worker_timeout=_IDLE,
        )
        self._outcomes = self._parallel(
            joblib.delayed(_attempt)(call) for call in calls
        )
        self._seen = {}

    def _outcome(self, index: int) -> _Outcome:
        """Waits for one call, passing over those that nobody asked for."""
        outcome = _Outcome(0.0)
        while self._next <= index:
            self._next += 1
            try:
                outcome = next(self._outcomes)
            except (
                StopIteration,
                process.BrokenProcessPool,
                pickle.PicklingError,
            ):
                return _Outcome(0.0)
        return outcome

    def wait(self, seconds: float | None) -> None:
        """Limits how long the next take waits before a TimeoutError.

        The error ends all processes, whatever they are doing.
        """
        self._parallel.timeout = seconds

    def take(self, index: int) -> tuple[Any, float]:
        """Returns the result of a call and its seconds of work.

        Args:
            index: Position of the call, larger than in any earlier request.
                The call runs here if its process failed.
        """
        outcome = self._outcome(index)
        if outcome.result is None:
            start = time.perf_counter()
            return self._calls[index](), time.perf_counter() - start
        _LAST["used"] = time.monotonic()
        for raised in outcome.raised:
            warnings.warn_explicit(*raised, registry=self._seen)
        return outcome.result, outcome.seconds

    def close(self) -> None:
        """Stops the calls that nobody waits for, such as after an error."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._outcomes.close()


def ahead(calls: list[abc.Callable[[], Any]], seconds: float) -> Ahead | None:
    """Starts calls in other processes, if that takes less time.

    Args:
        calls: Independent calls that return anything but None.
        seconds: Rough time that all calls take in one process.
    """
    count = min(processes(), len(calls))
    waiting = time.monotonic() - _LAST["used"] < _IDLE / 2
    if count < 2 or seconds < (_WARM if waiting else _COLD):
        return None
    return Ahead(calls, count)


def results(calls: list[abc.Callable[[], Any]], seconds: float) -> list:
    """Makes all calls, in other processes if that takes less time.

    Args:
        calls: Independent calls that return anything but None.
        seconds: Rough time that all calls take in one process.
    """
    with _processors.every():
        started = ahead(calls, seconds)
    if started is None:
        return [call() for call in calls]
    with contextlib.closing(started):
        return [started.take(index)[0] for index in range(len(calls))]
