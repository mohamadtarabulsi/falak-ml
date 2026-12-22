# SPDX-License-Identifier: SUL-1.0
"""Budget complete distribution trials on the same evidence used to rank."""

from collections import abc
import math
from typing import Any, TypeAlias

import pandas as pd

from falak_ml.forecast import _budget
from falak_ml.forecast import _quantile_candidates as candidates
from falak_ml.forecast import _quantile_holdout
from falak_ml.forecast.persistence_schema import (
    _fields,
    _integer,
    _sequence,
)
from falak_ml.forecast.stack import quantile_ensemble

_KEYS = ["origin", "unique_id", "horizon", "quantile"]


def annotate(rows, blended):
    """Carries the common training and release metadata onto a blend."""
    template = rows.loc[rows["model"] == rows["model"].iat[0]]
    metadata = template.drop(columns=["model", "prediction"])
    return metadata.merge(
        blended[[*_KEYS, "prediction", "model"]], on=_KEYS, validate="1:1"
    )


def validation(history, fitted, cutoff):
    """Restricts out-of-fold forecasts to labels released before selection."""
    if fitted is not None:
        history = pd.concat([history, annotate(history, fitted.backtest)])
    return history.loc[history["available_at"] < cutoff].reset_index(drop=True)


def select(history, live, lineup, policy):
    """Keeps matched released targets and optionally adds a rolling blend."""
    cutoff = live["origin"].iat[0]
    released = history["available_at"] < cutoff
    if not released.any():
        raise ValueError("No validation outcomes released before prediction")
    fitted = None
    if policy["ensemble"] and len(lineup) > 1:
        fitted = quantile_ensemble(
            history,
            live,
            by=policy["by"],
            method=(
                policy["ensemble"]
                if isinstance(policy["ensemble"], str)
                else "linear"
            ),
            min_samples=policy["min_samples"],
            average=policy["average"],
            horizon_weight=policy["horizon_weight"],
            candidates=tuple(lineup),
        )
        live = pd.concat([live, annotate(live, fitted.future)])
    return validation(history, fitted, cutoff), live, fitted


# Called with the name, scores or None after a failure, and progress so far.
OnCandidate: TypeAlias = abc.Callable[
    [str, dict[str, Any] | None, _budget.SearchReport], object
]


class Search:
    """Shares one soft deadline across native and calibrated candidates."""

    def __init__(
        self, models, policy, objective, time_limit, patience, on_candidate
    ):
        if on_candidate is not None and not callable(on_candidate):
            raise ValueError("on_candidate must be callable")
        keys = ["pinball" if policy["average"] == "micro" else "wql"]
        if objective is not None:
            keys = objective.keys
        self.budget = _budget.Budget(
            time_limit,
            patience,
            keys if patience is not None else [],
            track=on_candidate is not None,
        )
        self._score = patience is not None or on_candidate is not None
        self._models = tuple(models)
        self._policy = policy
        self._objective = objective
        self._callback = on_candidate
        self.skipped_models = ()

    def start(self):
        """Starts timing after data preparation."""
        self.budget.start()

    def _notify(self, name, scores, failed, stop):
        """Reports an isolated score snapshot, never unfinished candidates."""
        report = self.budget.report
        if stop:
            self.skipped_models = self._models[report.completed + failed :]
        if self._callback is not None:
            row = None if scores is None else scores.iloc[0].to_dict()
            self._callback(name, row, report)
        return stop

    def failed(self, name, completed, failed):
        """Charges failures against time without aging patience."""
        stop = self.budget.failed(completed, failed, len(self._models))
        return self._notify(name, None, failed, stop)

    def finished(self, name, history, live, failed):
        """Scores a complete trial using only the released labels."""
        if not self.budget.limited:
            return False
        scores = pd.DataFrame()
        if self._score:
            released = history["available_at"] < live["origin"].iat[0]
            if not released.any():
                raise ValueError(
                    "No validation outcomes released before prediction"
                )
            scores = _quantile_holdout.select(
                history.loc[released], self._policy, self._objective
            )
        stop = self.budget.finished(scores, len(self._models), skipped=failed)
        return self._notify(name, scores, failed, stop)


def decode(data, models, failures):
    """Checks search accounting against saved successes and failures."""
    _fields(data, "report skipped_models")
    info = data["report"]
    _fields(info, "requested completed elapsed stopped_by")
    skipped = _sequence(data["skipped_models"])
    taken = {
        *models,
        *(failures or {}),
        candidates.BLEND,
        "blend",
        "auto",
        "ensemble",
    }
    for name in skipped:
        if (
            not isinstance(name, str)
            or not name.isprintable()
            or not name.strip()
            or name.strip() != name
            or name in taken
        ):
            raise ValueError("Invalid skipped model name")
        taken.add(name)
    report = _budget.SearchReport(**info)
    if (
        not _integer(report.requested)
        or not _integer(report.completed)
        or report.completed != len(models)
        or report.requested != len(models) + len(failures or {}) + len(skipped)
        or not isinstance(report.elapsed, (float, int))
        or isinstance(report.elapsed, bool)
        or not 0 <= report.elapsed < math.inf
        or report.stopped_by not in (None, "time_limit", "patience")
        or bool(skipped) != (report.stopped_by is not None)
        or (report.stopped_by == "patience" and report.completed < 2)
    ):
        raise ValueError("Invalid quantile search report")
    return report, skipped
