# SPDX-License-Identifier: SUL-1.0
"""Fits and evaluates a separate model lineup on each series' own calendar."""

from collections import abc
import concurrent.futures
import importlib
from typing import Any

import pandas as pd

from falak_ml.forecast._types import Forecasters
from falak_ml.forecast import _validation
from falak_ml.forecast import _objective
from falak_ml.forecast import runner
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.panel import _series_ids


def _identified(data: DataSource) -> pd.DataFrame:
    """Rejects missing or ambiguous IDs before grouping."""
    data = read_data(data)
    if data.empty or not data.columns.is_unique or data.columns.nlevels != 1:
        raise ValueError("Expected nonempty data with distinct column names")
    frame = data.reset_index(drop=True)
    frame["unique_id"] = _series_ids(frame)
    return frame


def _overrides(
    frequencies: abc.Mapping[str, str] | None, ids: set[str]
) -> dict[str, str]:
    """Checks for misspelled IDs before fitting any models."""
    if frequencies is None:
        return {}
    if not isinstance(frequencies, abc.Mapping):
        raise ValueError("frequencies must map string IDs to frequencies")
    overrides = dict(frequencies)
    for key in overrides:
        if not isinstance(key, str) or key not in ids:
            raise ValueError(f"Unknown series ID in frequencies: {key!r}")
    return overrides


def _worker_data(frame: pd.DataFrame, known: abc.Sequence) -> pd.DataFrame:
    """Leaves unrelated columns and frame metadata on the caller's machine."""
    if (
        isinstance(known, str)
        or not isinstance(known, abc.Sequence)
        or not all(isinstance(name, str) for name in known)
    ):
        raise ValueError("known must be a sequence of column names")
    columns = ["unique_id", "ds", "y", "available_at"]
    if known:
        columns.extend(["known_at", *known])
    selected = frame.loc[:, frame.columns.isin(columns)]
    selected.attrs = {}
    return selected


def _distributed(
    client: Any, evaluate: abc.Callable, groups: abc.Iterable
) -> list[runner.Run]:
    """Scatters whole series once and gathers fits in input order."""
    try:
        distributed = importlib.import_module("distributed")
    except ImportError as error:
        raise ImportError(
            "Install falak-ml[distributed] to use a Dask client"
        ) from error
    if (
        not isinstance(client, distributed.Client)
        or client.status != "running"
        or client.asynchronous
    ):
        raise ValueError("Expected a running synchronous Dask Client")

    # Private keys ensure cancellation cannot affect another run's work.
    inputs = client.scatter(list(groups), hash=False)
    jobs = []
    try:
        jobs = client.map(evaluate, inputs, pure=False)
        return client.gather(jobs)
    except Exception:
        client.cancel(jobs)
        raise
    finally:
        for future in (*jobs, *inputs):
            future.release()


def run_independent(
    data: DataSource,
    models: Forecasters | None = None,
    *,
    frequencies: abc.Mapping[str, str] | None = None,
    workers: int = 1,
    client: Any = None,
    **kwargs: Any,
) -> runner.Run:
    """Compares local forecasts on series with different dates or frequencies.

    Args:
        data: Any read_data source. Each series needs a regular calendar
            but start dates, end dates and publication delays may differ.
        models: Shared names and callables. Each call must fit afresh without
            retaining observations from other series or origins.
        frequencies: Per-series frequency overrides keyed by string ID.
            Other IDs use freq, which defaults to daily.
        workers: Maximum number of series to process concurrently in threads.
            Defaults to sequential execution. Shared model callables must be
            thread-safe when workers exceeds one.
        client: A running synchronous Dask distributed Client. Each task fits
            one complete series on a worker. Leave workers at one and provide
            serializable callables. The caller owns the cluster and client.
        **kwargs: Options for run, including required horizon and windows.
            Counts such as horizon and step use each series' own periods.

    Returns:
        A Run with independent backtests, model choices, intervals and live
        forecasts. The leaderboard pools scored rows across all series.
    """
    workers = _validation.positive(workers, "workers")
    frame = _identified(data)
    overrides = _overrides(frequencies, set(frame["unique_id"]))
    default = kwargs.pop("freq", "D")
    if models is not None:
        if not isinstance(models, abc.Mapping):
            raise ValueError("models must map unique names to forecasters")
        models = dict(models)

    def evaluate(item: tuple[str, pd.DataFrame, str]) -> runner.Run:
        key, series, freq = item
        try:
            return runner.run(series, models, freq=freq, **kwargs)
        except Exception as error:
            error.add_note(f"Series {key!r} with freq={freq!r}")
            raise

    if client is not None:
        if workers != 1:
            raise ValueError("Leave workers=1 when using a Dask client")
        frame = _worker_data(frame, kwargs.get("known", ()))
    groups = (
        (key, series, overrides.get(key, default))
        for key, series in frame.groupby("unique_id", sort=True)
    )
    if client is not None:
        results = _distributed(client, evaluate, groups)
    elif workers == 1:
        results = [evaluate(item) for item in groups]
    else:
        with concurrent.futures.ThreadPoolExecutor(workers) as pool:
            # map preserves ID order even when later series finish first.
            results = list(pool.map(evaluate, groups))
    return _combine_runs(results)


def _combine_runs(results: list[runner.Run]) -> runner.Run:
    """Combines independent forecasts and pools their historical scores."""
    names = set(results[0].leaderboard["model"])
    for result in results[1:]:
        if set(result.leaderboard["model"]) != names:
            key = result.future["unique_id"].iat[0]
            raise ValueError(f"Inconsistent model names for series {key!r}")

    past = pd.concat([item.backtest for item in results], ignore_index=True)
    future = pd.concat([item.future for item in results], ignore_index=True)
    board = _objective.from_board(results[0].leaderboard).leaderboard(past)
    return runner.Run(past, board, future)
