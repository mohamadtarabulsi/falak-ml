# SPDX-License-Identifier: SUL-1.0
"""Model selection on a shared, partitioned Dask panel."""

from collections import abc
import dataclasses
import functools
import math
import os
from pathlib import Path
from typing import Any

import pandas as pd

from falak_ml.forecast import _distributed_trial_cache
from falak_ml.forecast import _objective
from falak_ml.forecast import _validation
from falak_ml.forecast import distributed_cv
from falak_ml.forecast import distributed_frame_cv as cv
from falak_ml.forecast import distributed_tuning
from falak_ml.forecast import scoring
from falak_ml.forecast.fitted import _training_leads
from falak_ml.forecast.pooled import _Pooled
from falak_ml.forecast.tuning import _Grid

# Reuse the fold planner so both phases share exactly the same worker shards.
# pylint: disable=protected-access


@dataclasses.dataclass(frozen=True)
class FrameTuningResult:
    """Candidate scores and later forecasts retained on Dask workers."""

    best_model: str
    best: dict[str, _Pooled]
    cutoff: pd.Timestamp
    validation: pd.DataFrame
    holdout: pd.DataFrame
    predictions: Any
    parameters: dict[str, dict[str, Any]]
    resumed: tuple[str, ...] = ()

    @property
    def best_params(self) -> dict[str, Any]:
        """Returns the winning settings for a grid of candidates."""
        return self.parameters.get(self.best_model, {}).copy()


def _summary(
    rows: pd.DataFrame,
    objective: _objective.Objective,
    cutoff: pd.Timestamp | None,
) -> dict:
    """Excludes late outcomes here so workers never send them for ranking."""
    if cutoff is not None:
        rows = rows.loc[rows["available_at"] < cutoff]
    if rows.empty:
        return {}
    board = scoring.scores(
        rows, direction=objective.track, smape=objective.metric == "smape"
    )
    return board.set_index("model").to_dict("index")


def _record(
    name: str,
    summaries: list[dict],
    objective: _objective.Objective,
) -> dict:
    """Reduces unequal partitions using observation counts, not shard counts."""
    parts = [summary[name] for summary in summaries if name in summary]
    count = sum(part["n"] for part in parts)
    if not count:
        raise ValueError("No validation labels released before the holdout")
    row = {"model": name, "n": count}
    for metric in dict.fromkeys(("mae", objective.metric)):
        # Scale first to avoid overflow on large finite targets.
        scale = max(part[metric] for part in parts) or 1.0
        total = math.fsum(part[metric] / scale * part["n"] for part in parts)
        row[metric] = total / count * scale
    if objective.track:
        misses = sum(part["n_misses"] for part in parts)
        row.update(
            n_misses=misses,
            miss_rate=misses / count,
            direction_accuracy=1 - misses / count,
        )
    return row


def _score(
    rows: Any,
    models: dict[str, _Pooled],
    objective: _objective.Objective,
    cutoff: pd.Timestamp | None,
) -> pd.DataFrame:
    """Collects only per-candidate counts and means from each worker."""
    client = next(iter(models.values())).client
    summaries = client.gather(
        [
            client.submit(_summary, part, objective, cutoff)
            for part in client.compute(rows.to_delayed())
        ]
    )
    board = pd.DataFrame(
        [_record(name, summaries, objective) for name in models]
    )
    return _rank(board, objective)


def _rank(board: pd.DataFrame, objective: _objective.Objective) -> pd.DataFrame:
    """Applies the current ranking rules even when reusing cached errors."""
    if objective.direction_penalty is not None:
        board["direction_penalty"] = objective.direction_penalty
        board["loss"] = objective.penalized(
            board[objective.metric].to_numpy(), board["miss_rate"].to_numpy()
        )
    return board.sort_values(objective.keys, kind="stable", ignore_index=True)


def _validate(
    plan: cv._Plan,
    schedule: dict,
    cutoff: pd.Timestamp,
    interval: int | None,
    max_history: int | None,
    objective: _objective.Objective,
    checkpoint_dir: str | os.PathLike[str] | None,
    steady: abc.Callable[[abc.Callable[[], Any]], tuple[Any, bool]],
) -> tuple[pd.DataFrame, tuple[str, ...]]:
    """Shares folds by default or checkpoints one candidate at a time."""

    def run(candidates: dict, ranking: _objective.Objective) -> pd.DataFrame:
        rows = cv._run(plan, candidates, schedule, interval, max_history)
        return _score(rows, candidates, ranking, cutoff)

    if checkpoint_dir is None:
        return steady(functools.partial(run, plan.lineup, objective))[0], ()

    trials = _distributed_trial_cache.trials(
        Path(checkpoint_dir), plan, schedule, cutoff, interval, max_history
    )
    complete = _objective.Objective(direction=True, metric="smape")
    records = []
    resumed = []
    for name, trial in trials.items():
        summary = trial.read()
        if summary is None:
            candidate = {name: plan.lineup[name]}
            board, kept = steady(functools.partial(run, candidate, complete))
            summary = board.to_dict("records")[0]
            if kept:
                trial.write(summary)
        else:
            resumed.append(name)
        records.append(_record(name, [{name: summary}], objective))
    return _rank(pd.DataFrame(records), objective), tuple(resumed)


def tune_distributed_frame(
    data: Any,
    models: abc.Mapping[str, _Pooled],
    *,
    horizon: int | abc.Sequence[int],
    windows: int,
    holdout: int,
    step: int | None = None,
    refit: bool | int = True,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    max_history: int | None = None,
    sample_weight: str | None = None,
    metric: str = "mae",
    direction: bool = False,
    direction_penalty: float | None = None,
    checkpoint_dir: str | os.PathLike[str] | None = None,
) -> FrameTuningResult:
    """Ranks candidates on workers before fitting the winner on later folds.

    Args:
        data: Dask DataFrame in distributed_backtest_frame format.
        models: Candidates sharing one Dask client and partition count.
        horizon: Maximum lead or increasing sequence of leads to score.
        windows: Number of validation origins before the held-out block.
        holdout: Number of later origins reserved for the winner.
        step: Spacing of origins in periods. Defaults to the maximum lead.
        refit: Refit every origin, once per block or every N origins.
        freq: Pandas frequency of the shared calendar.
        known: Numeric covariates available before each origin.
        static: Constant numeric attributes known before the series starts.
        max_history: Maximum training periods per series.
        sample_weight: Weight column used for training only.
        metric: Rank by mean absolute error (mae) or symmetric percentage
            error (smape). Every eligible forecast receives equal weight.
        direction: Prioritize the lowest fraction of wrong directions.
        direction_penalty: Extra loss per direction miss in metric units.
            Cannot be combined with direction=True.
        checkpoint_dir: Optional trusted directory on the driver. Saves
            aggregate validation scores after each candidate. Reuse it to
            resume completed trials. The holdout always runs from scratch.

    Returns:
        Validation scores for outcomes released strictly before cutoff,
        all held-out scores for the winning recipe and a Dask DataFrame
        of its held-out predictions. Ties keep the input model order.
        The resumed tuple lists candidates read from a checkpoint.
        Use fit_distributed_frame to refit the winner for deployment.
    """
    objective = _objective.Objective(direction, metric, direction_penalty)
    if objective.balanced is not None:
        raise ValueError("Expected metric 'mae' or 'smape' for Dask frames")
    requested = _training_leads(horizon, "direct")
    windows = _validation.positive(windows, "windows")
    holdout = _validation.positive(holdout, "holdout")
    interval = distributed_cv._interval(refit, None, None)
    plan = cv._prepare(
        data,
        models,
        requested,
        windows + holdout,
        step,
        freq,
        known,
        sample_weight,
        static,
    )
    items = list(plan.schedule.items())
    cutoff = items[windows][0]
    client = next(iter(plan.lineup.values())).client
    steady = functools.partial(
        distributed_tuning._steady, client, distributed_tuning._threads(client)
    )
    validation, resumed = _validate(
        plan,
        dict(items[:windows]),
        cutoff,
        interval,
        max_history,
        objective,
        checkpoint_dir,
        steady,
    )
    name = validation["model"].iat[0]
    best = {name: plan.lineup[name]}
    block = dict(items[windows:])
    predictions, _ = steady(
        lambda: cv._run(plan, best, block, interval, max_history)
    )
    return FrameTuningResult(
        name,
        best,
        cutoff,
        validation,
        _score(predictions, best, objective, None),
        predictions,
        models.settings() if isinstance(models, _Grid) else {},
        resumed,
    )
