# SPDX-License-Identifier: SUL-1.0
"""Parallel independent forecasting on an initialized Ray Core cluster."""

from collections import abc
import importlib
import itertools
import logging
from typing import Any

import pandas as pd

from falak_ml.forecast import _output
from falak_ml.forecast._types import Forecasters
from falak_ml.forecast import _validation
from falak_ml.forecast import runner
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.independent import (
    _combine_runs,
    _identified,
    _overrides,
    _worker_data,
)

_Models = Forecasters
_Frequencies = abc.Mapping[str, str]
_Result = pd.DataFrame | runner.Run
_LOG = logging.getLogger(__name__)
_RESTARTS = 3


def _cluster() -> Any:
    """Leaves the Ray runtime and cluster lifetime under caller control."""
    try:
        ray = importlib.import_module("ray")
    except ImportError as error:
        raise ImportError("Install falak-ml[ray]") from error
    if not ray.is_initialized():
        raise RuntimeError("Call ray.init() before forecasting")
    return ray


def _reduce(parts: list, merge: Any) -> Any:
    """Builds a balanced tree of Ray tasks without fetching intermediates."""
    while len(parts) > 1:
        pairs = zip(parts[::2], parts[1::2])
        carry = parts[-1:] if len(parts) % 2 else []
        parts = [merge.remote(a, b) for a, b in pairs] + carry
    return parts[0]


def _tree(ray, shards, summarize, merge, limit, *args, capture=None):
    """Reduces bounded batches of shard tasks without loading the result."""
    items = enumerate(shards)
    levels = {}
    while True:
        batch = [
            summarize.remote(frame, *args, index)
            for index, frame in itertools.islice(items, limit)
        ]
        if not batch:
            break
        if capture is not None:
            capture.extend(block for block, _ in batch)
            batch = [summary for _, summary in batch]
        root = _reduce(batch, merge)
        # One aggregate per power of two keeps the inter-batch tree shallow.
        level = 0
        while level in levels:
            root = merge.remote(levels.pop(level), root)
            level += 1
        ray.wait([root], fetch_local=False)
        levels[level] = root
    if not levels:
        return None
    roots = [levels[k] for k in sorted(levels, reverse=True)]
    return _reduce(roots, merge)


def _reserve(ray: Any, group: Any, workers: int, timeout: int) -> None:
    """Waits until every training worker has a CPU of its own."""
    try:
        ray.get(group.ready(), timeout=timeout)
    except ray.exceptions.GetTimeoutError as error:
        total = ray.cluster_resources().get("CPU", 0)
        raise TimeoutError(
            f"Ray did not free {workers} CPUs within {timeout} seconds. "
            f"num_workers={workers} needs one each. The cluster has "
            f"{total:g} in total. Lower num_workers, wait for other jobs or "
            "raise timeout"
        ) from error


def _collective(ray: Any, tasks: list, timeout: int) -> list:
    """Waits for every rank and names a lost process ahead of other errors.

    The remaining ranks fail as well once a peer's connection closes, and
    their network errors can arrive first.
    """
    try:
        return ray.get(tasks, timeout=timeout)
    except ray.exceptions.RayTaskError:
        done, _ = ray.wait(tasks, num_returns=len(tasks), timeout=5)
        for task in done:
            try:
                ray.get(task)
            except ray.exceptions.RayTaskError:
                continue
        raise


def _restarted(ray: Any, train: abc.Callable[[], Any]) -> Any:
    """Trains again on new workers after Ray loses one of the processes.

    The prepared rows are in the object store, so only training repeats.
    """
    for attempt in range(1, _RESTARTS + 1):
        try:
            return train()
        except ray.exceptions.RayActorError as error:
            _LOG.warning(
                "Ray lost a training worker: %s\nStarting all workers again, "
                "attempt %s of %s",
                error,
                attempt,
                _RESTARTS,
            )
    return train()


def _evaluate(
    series: pd.DataFrame,
    freq: str,
    plan: tuple[abc.Callable, _Models | None, dict],
) -> _Result:
    """Executes all origins of a single series on one worker."""
    operation, models, options = plan
    return operation(series, models, freq=freq, **options)


def _dispatch(
    operation: abc.Callable,
    data: DataSource,
    models: _Models | None,
    frequencies: _Frequencies | None,
    max_pending: int,
    *,
    freq: str = "D",
    **options,
) -> list:
    """Submits a bounded set of tasks and restores deterministic ID order."""
    ray = _cluster()
    limit = _validation.positive(max_pending, "max_pending")
    frame = _identified(data)
    overrides = _overrides(frequencies, set(frame["unique_id"]))
    frame = _worker_data(frame, options.get("known", ()))
    if models is not None:
        models = _output.lineup(models)

    # Share large serialized models by reference across tasks.
    plan = ray.put((operation, models, options))
    task = ray.remote(num_cpus=1)(_evaluate)
    pending = {}
    results = {}

    def collect():
        completed, _ = ray.wait(list(pending), num_returns=1)
        ref = completed[0]
        key, calendar = pending.pop(ref)
        try:
            results[key] = ray.get(ref)
        except Exception as error:
            error.add_note(f"Series {key!r} with freq={calendar!r}")
            raise

    try:
        for key, series in frame.groupby("unique_id", sort=True):
            if len(pending) >= limit:
                collect()
            calendar = overrides.get(key, freq)
            pending[task.remote(series, calendar, plan)] = (key, calendar)
        while pending:
            collect()
    finally:
        for ref in pending:
            ray.cancel(ref)
    return [results[key] for key in sorted(results)]


def ray_predict(
    data: DataSource,
    models: _Models | None = None,
    *,
    horizon: int,
    frequencies: _Frequencies | None = None,
    max_pending: int = 32,
    **kwargs: Any,
) -> pd.DataFrame:
    """Fits a model lineup per ID and returns point forecasts in ID order.

    Args:
        data: Any read_data source. Series may have different calendars.
        models: Named serializable forecasters that fit afresh at each origin.
        horizon: Number of scored periods after any target release gap.
        frequencies: Frequency overrides keyed by string ID.
        max_pending: Maximum number of outstanding series tasks in Ray.
        **kwargs: Additional predict options, including freq, known and
            max_history. Start Ray with ray.init() before calling this function.

    Returns:
        The concatenated per-series predict outputs.
    """
    results = _dispatch(
        runner.predict,
        data,
        models,
        frequencies,
        max_pending,
        horizon=horizon,
        **kwargs,
    )
    return pd.concat(results, ignore_index=True)


def ray_backtest(
    data: DataSource,
    models: _Models | None = None,
    *,
    horizon: int,
    windows: int,
    frequencies: _Frequencies | None = None,
    max_pending: int = 32,
    **kwargs: Any,
) -> pd.DataFrame:
    """Evaluates historical forecasts independently in Ray worker processes.

    Args:
        data: Any read_data source, as in ray_predict.
        models: Named serializable forecasters, or the backtest defaults.
        horizon: Number of scored periods per historical origin.
        windows: Number of historical origins on each series' own calendar.
        frequencies: Frequency overrides keyed by string ID.
        max_pending: Maximum number of outstanding series tasks in Ray.
        **kwargs: Additional backtest options, including step, freq, known,
            level, select, ensemble, metric and direction.

    Returns:
        The concatenated per-series backtest outputs in ID order.
    """
    results = _dispatch(
        runner.backtest,
        data,
        models,
        frequencies,
        max_pending,
        horizon=horizon,
        windows=windows,
        **kwargs,
    )
    return pd.concat(results, ignore_index=True)


def ray_run(
    data: DataSource,
    models: _Models | None = None,
    *,
    horizon: int,
    windows: int,
    frequencies: _Frequencies | None = None,
    max_pending: int = 32,
    **kwargs: Any,
) -> runner.Run:
    """Fits and scores independent historical and live forecasts on Ray.

    Args:
        data: Any read_data source, as in ray_predict.
        models: Named serializable forecasters, or the run defaults.
        horizon: Number of scored periods per origin.
        windows: Number of historical origins before the live forecast.
        frequencies: Frequency overrides keyed by string ID.
        max_pending: Maximum number of outstanding series tasks in Ray.
        **kwargs: Additional run options, including freq, known, step,
            calibration_window, direction, metric and direction_penalty.

    Returns:
        A Run with per-series calibration, model choices and predictions.
        The leaderboard pools all historical predictions on the driver.
    """
    results = _dispatch(
        runner.run,
        data,
        models,
        frequencies,
        max_pending,
        horizon=horizon,
        windows=windows,
        **kwargs,
    )
    return _combine_runs(results)
