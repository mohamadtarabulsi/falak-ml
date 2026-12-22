# SPDX-License-Identifier: SUL-1.0
"""Stop model searches between complete chronological evaluations."""

from collections import abc
import dataclasses
import functools
import math
import numbers
from time import perf_counter

import numpy as np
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
    """Tracks improvements on a fixed set of released validation labels."""

    def __init__(
        self,
        time_limit: float | None,
        patience: int | None,
        keys: list[str],
        *,
        track: bool = False,
    ):
        if time_limit is not None:
            try:
                if (
                    not isinstance(time_limit, numbers.Real)
                    or isinstance(time_limit, (bool, np.timedelta64))
                    or not 0 < float(time_limit) < math.inf
                ):
                    raise ValueError
            except (ValueError, OverflowError) as error:
                raise ValueError(
                    "time_limit must be a finite positive number of seconds"
                ) from error
            time_limit = float(time_limit)
        self._limit = time_limit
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
        self.report = None

    @property
    def limited(self) -> bool:
        """Returns whether the search needs per-candidate checks."""
        return (
            self._track or self._limit is not None or self._patience is not None
        )

    def reserve(self, search_work: int, later_work: int) -> None:
        """Leaves a proportional share of a soft deadline for later fits."""
        if self._limit is not None:
            self._limit *= search_work / (search_work + later_work)

    @property
    def elapsed(self) -> float:
        """Returns the cumulative time since the first search trial."""
        return perf_counter() - self._start

    def start(self) -> None:
        """Starts the search clock after data preparation."""
        if self.limited:
            self._start = perf_counter()

    def finished(self, row: pd.DataFrame, total: int, *, skipped=0) -> bool:
        """Records a complete candidate and decides whether to stop."""
        if not self.limited:
            return False
        score = tuple(row[key].item() for key in self._keys)
        if self._best is None or score < self._best:
            self._best = score
            self._stale = 0
        else:
            self._stale += 1
        elapsed = self.elapsed
        count = 1 if self.report is None else self.report.completed + 1
        reason = None
        if count + skipped < total:
            if self._limit is not None and elapsed >= self._limit:
                reason = "time_limit"
            elif self._patience is not None and self._stale >= self._patience:
                reason = "patience"
        self.report = SearchReport(total, count, elapsed, reason)
        return reason is not None

    def failed(self, completed, skipped, total):
        """Charges failed attempts against time without changing patience."""
        if not self.limited:
            return False
        elapsed = self.elapsed
        stop = (
            completed + skipped < total
            and self._limit is not None
            and elapsed >= self._limit
        )
        self.report = SearchReport(
            total, completed, elapsed, "time_limit" if stop else None
        )
        return stop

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
            if failures is None:
                frame = validate(lineup)
            else:
                try:
                    frame = errors.capture(validate, lineup)
                except errors.EstimatorFailure as error:
                    failures[name] = error.details
                    if self.failed(len(frames), len(failures), len(candidates)):
                        break
                    continue
            frames.append(frame)
            board = frame if score is None else score(frame)
            if self.finished(
                board, len(candidates), skipped=len(failures or {})
            ):
                break
        if not frames:
            raise ValueError(
                f"No model completed validation. Failures {failures}"
            )
        result = pd.concat(frames, ignore_index=True)
        if score is None:
            result.sort_values(
                self._keys, kind="stable", ignore_index=True, inplace=True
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
