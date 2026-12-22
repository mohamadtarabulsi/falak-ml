# SPDX-License-Identifier: SUL-1.0
"""Stop model searches near a time limit or without progress."""

from collections import abc
import dataclasses
import functools
from time import perf_counter

import pandas as pd

from falak_ml.forecast import _candidate_errors as errors
from falak_ml.forecast import _output
from falak_ml.forecast import _progress
from falak_ml.forecast import _validation
from falak_ml.forecast.regression import _Regression


@dataclasses.dataclass(frozen=True)
class SearchReport:
    """Progress at a candidate or portfolio stopping point.

    Attributes:
        requested: Candidate count before applying the budget.
        completed: Candidates evaluated over all validation windows.
        elapsed: Seconds since search started, including suggestions.
        stopped_by: "time_limit", "patience" or None when all trials finished.
    """

    requested: int
    completed: int
    elapsed: float
    stopped_by: str | None


class Budget:
    """Tracks improvements on a fixed set of released validation labels.

    Attributes:
        report: Progress so far, or None before the first candidate.
        fits: Validation fits of the running candidate so far.
        later: Fits that it needs after the search.
        unfinished: Diagnostics of the candidate dropped by the time limit.
    """

    def __init__(
        self,
        time_limit: float | None,
        patience: int | None,
        keys: list[str],
        *,
        track: bool = False,
        single: bool = False,
    ):
        """Checks the settings.

        Args:
            time_limit: Seconds for the search and the fits after it.
            patience: Candidates in a row without improvement.
            keys: Columns that rank the candidates.
            track: Keep a report without a limit or patience.
            single: Only the best candidate needs fits after the search.
        """
        self._limit = self._deadline = _validation.time_limit(time_limit)
        self._patience = (
            None
            if patience is None
            else _validation.positive(patience, "patience")
        )
        self._track = track
        self._keys = keys
        self._start = None
        self._best = None
        self._stale = 0
        self._single = single
        self._kept = 0.0
        self.report = None
        self.fits = self.later = 0
        self.unfinished = {}

    @property
    def limited(self) -> bool:
        """Returns whether the search needs per-candidate checks."""
        return (
            self._track or self._limit is not None or self._patience is not None
        )

    @property
    def time_limit(self) -> float | None:
        """Returns the seconds after which no further trial starts."""
        return self._deadline

    def reserve(self, search_work: float, later_work: float) -> None:
        """Leaves a proportional share of a soft deadline for later fits."""
        if self._limit is not None:
            share = search_work / (search_work + later_work)
            self._deadline = self._limit * share

    @property
    def elapsed(self) -> float:
        """Returns the cumulative time since the first search trial."""
        return perf_counter() - self._start

    def start(self) -> None:
        """Starts the search clock after data preparation."""
        if self.limited:
            self._start = perf_counter()

    def left(self) -> float | None:
        """Returns the seconds left for the running candidate.

        The result is None without a limit. It is also None until one candidate
        has finished, because a search needs a model to return.
        """
        if self._limit is None or not (self.report and self.report.completed):
            return None
        return self._deadline - self.elapsed

    def _keep(self, elapsed: float, improved: bool) -> None:
        """Keeps time for the later fits, at the pace of the finished ones."""
        before = self.report.elapsed if self.report else 0.0
        seconds = (elapsed - before) * self.later / max(self.fits, 1)
        self.fits = 0
        if not self._single:
            self._kept += seconds
        elif improved:
            self._kept = seconds
        if self._kept:
            self.reserve(elapsed, self._kept)

    def finished(self, row: pd.DataFrame, total: int, *, skipped=0) -> bool:
        """Records a complete candidate and decides whether to stop."""
        if not self.limited:
            return False
        score = tuple(row[key].item() for key in self._keys)
        improved = self._best is None or score < self._best
        if improved:
            self._best = score
            self._stale = 0
        else:
            self._stale += 1
        elapsed = self.elapsed
        self._keep(elapsed, improved)
        count = 1 if self.report is None else self.report.completed + 1
        reason = None
        if count + skipped < total:
            if self._limit is not None and elapsed >= self._deadline:
                reason = "time_limit"
            elif self._patience is not None and self._stale >= self._patience:
                reason = "patience"
        self.report = SearchReport(total, count, elapsed, reason)
        return reason is not None

    def failed(self, completed, skipped, total):
        """Charges failed attempts against time without changing patience."""
        if not self.limited:
            return False
        self.fits = 0
        elapsed = self.elapsed
        stop = (
            completed + skipped < total
            and self._limit is not None
            and elapsed >= self._deadline
        )
        self.report = SearchReport(
            total, completed, elapsed, "time_limit" if stop else None
        )
        return stop

    def lost(self, name, error, failures, completed, total) -> bool:
        """Records a candidate without a score and decides whether to stop."""
        if isinstance(error, errors.Unfinished):
            self.unfinished[name] = error.details
            self.report = SearchReport(
                total, completed, self.elapsed, "time_limit"
            )
            return True
        if failures is None:
            raise error
        failures[name] = error.details
        return self.failed(completed, len(failures), total)

    def failures(self, failures):
        """Lists the unfinished candidate next to the ones that failed."""
        return {**(failures or {}), **self.unfinished} or failures

    def evaluate(
        self,
        candidates: dict[str, abc.Callable],
        validate: abc.Callable,
        score: abc.Callable | None = None,
        *,
        failures=None,
    ) -> pd.DataFrame:
        """Collects validation rows or sorted scores in candidate order."""
        if not self.limited and failures is None:
            return validate(candidates)
        frames = []
        self.start()
        for name, model in _progress.each(candidates, "validation_seconds"):
            lineup = {name: model}
            try:
                if failures is None:
                    frame = validate(lineup)
                else:
                    frame = errors.capture(validate, lineup)
            except errors.EstimatorFailure as error:
                if self.lost(
                    name, error, failures, len(frames), len(candidates)
                ):
                    break
                continue
            frames.append(frame)
            board = frame if score is None else score(frame)
            if self.finished(
                board, len(candidates), skipped=len(failures or {})
            ):
                break
        if not frames:
            raise errors.nobody("No model completed validation", failures)
        result = pd.concat(frames, ignore_index=True)
        if score is None:
            result = result.sort_values(
                self._keys, kind="stable", ignore_index=True
            )
        return result


def validation_models(candidates, failures):
    """Wraps callable forecasts while preserving native estimator boundaries."""
    if failures is None:
        return candidates
    return {
        name: (
            model
            if isinstance(model, _Regression)
            else functools.partial(errors.call, "forecast", model)
        )
        for name, model in _output.lineup(candidates).items()
    }
