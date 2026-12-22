# SPDX-License-Identifier: SUL-1.0
"""Rolling validation with Dask histories, training and forecasts on workers."""

from collections import abc
import dataclasses
import importlib
import operator
from typing import Any

import pandas as pd

from falak_ml.forecast import _frequencies
from falak_ml.forecast import _distributed_direct as direct
from falak_ml.forecast import _distributed_folds as folds
from falak_ml.forecast import _distributed_history
from falak_ml.forecast import _distributed_partitions as partitions
from falak_ml.forecast import _output
from falak_ml.forecast import _prediction_hooks as hooks
from falak_ml.forecast import _ragged
from falak_ml.forecast import _validation
from falak_ml.forecast import distributed
from falak_ml.forecast import distributed_cv
from falak_ml.forecast import _distributed_transforms as targets
from falak_ml.forecast.fitted import _training_leads
from falak_ml.forecast.pooled import (
    _dependencies,
    _Pooled,
    _workers,
)

# Use the existing squared-error fit and the same release checks as local CV.
# pylint: disable=protected-access


def _schedule(
    client: Any,
    shards: list,
    horizon: int,
    windows: int,
    step: int | None,
) -> dict[pd.Timestamp, pd.Timestamp]:
    """Makes every series stop at the earliest unpublished target."""
    schedules = client.gather(
        [
            client.submit(folds.schedule, shard, horizon, windows, step)
            for shard in shards
        ]
    )
    dates, origins = schedules[0]
    if any(
        other != dates or stops.keys() != origins.keys()
        for other, stops in schedules
    ):
        raise ValueError(
            "Expected the same observed calendar in all partitions"
        )
    return {
        origin: min(stops[origin] for _, stops in schedules)
        for origin in origins
    }


def _fit(
    model: _Pooled,
    windows: list,
    ids: tuple[str, ...],
    schema: _ragged.Schema,
    horizon: int,
    stop: pd.Timestamp,
    weighted: bool,
) -> targets.Local:
    """Trains one global model and collects only trees and bounded state."""
    learner = _distributed_history._learner(model, None)
    schedule = direct.plan(horizon, model)

    def build(lead: int) -> list:
        return [
            model.client.submit(
                folds.block, window, learner, targets.configure(model), lead
            )
            for window in windows
        ]

    cache = direct.prepare(model, schedule, weighted, build)
    return direct.fit(
        model, learner, schema, ids, stop, schedule, (rows for _, rows in cache)
    )


def _results(
    client: Any,
    shards: list,
    forecasts: list,
    groups: list[tuple[str, ...]],
    names: list[str],
    horizon: int,
    level: float | None,
    calibration_window: int | None,
) -> Any:
    """Returns partitions backed by worker futures without collecting rows."""
    frames = []
    start = 0
    for shard, outputs, group in zip(shards, forecasts, groups, strict=True):
        frames.append(
            client.submit(
                folds.finish,
                shard,
                outputs,
                names,
                level,
                calibration_window,
                start,
            )
        )
        start += len(group) * horizon * len(outputs) * len(names)
    dtypes = client.gather(
        [client.submit(folds.metadata, frame) for frame in frames]
    )
    meta = pd.DataFrame(
        {name: pd.Series(dtype=dtype) for name, dtype in dtypes[0]}
    )
    with client.as_current():
        dd = importlib.import_module("dask.dataframe")
        return dd.from_delayed(frames, meta=meta)


def distributed_backtest_frame(
    data: Any,
    models: abc.Mapping[str, _Pooled],
    *,
    horizon: int | abc.Sequence[int],
    windows: int,
    step: int | None = None,
    refit: bool | int = True,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    max_history: int | None = None,
    sample_weight: str | None = None,
    level: float | None = 0.9,
    calibration_window: int | None = None,
    before_predict: hooks.Before | None = None,
    after_predict: hooks.After | None = None,
) -> Any:
    """Backtests pooled models directly on a partitioned Dask DataFrame.

    Every series must share the same regular observed calendar. Forecasting
    and interval calibration run on groups of complete series. At each origin
    a late target in any partition delays the entire panel. Models share one
    client and partition count. The driver coordinates one origin at a time.

    Args:
        data: Dask DataFrame with unique_id, ds, y and optional available_at.
        models: Mapping from model names to distributed_model configurations.
        horizon: Scored periods or increasing leads to report.
        windows: Number of origins to evaluate.
        step: Distance between origins. Defaults to horizon.
        refit: True trains at every origin. False trains at the first. A
            positive integer refits every such number of origins. Between
            fits, released targets still advance the lag state.
        freq: Pandas frequency of the shared calendar.
        known: Numeric covariates with known_at strictly before the origin.
        static: Constant numeric attributes known before the series starts.
        max_history: Maximum training periods per series, which must include
            every newly released period between fits.
        sample_weight: Weight column available with y, used only for fitting.
        level: Nominal interval coverage or None for point forecasts only.
        calibration_window: Maximum released errors per ID, model and lead.
        before_predict: Worker callback replacing one partition's features
            before each forecast step. Preserve columns and index.
        after_predict: Worker callback replacing a prediction Series with
            the same index. These values feed subsequent recursive steps.

    Returns:
        A Dask DataFrame with the distributed_backtest columns. Output
        partitions are grouped by ID. Compute or write on the same client.
    """
    requested = _training_leads(horizon, "direct")
    windows = _validation.positive(windows, "windows")
    interval = distributed_cv._interval(refit, before_predict, after_predict)
    if level is None and calibration_window is not None:
        raise ValueError("calibration_window requires a level")
    plan = _prepare(
        data,
        models,
        requested,
        windows,
        step,
        freq,
        known,
        sample_weight,
        static,
    )
    return _run(
        plan,
        plan.lineup,
        plan.schedule,
        interval,
        max_history,
        level,
        calibration_window,
        before_predict,
        after_predict,
    )


@dataclasses.dataclass(frozen=True)
class _Plan:
    """Complete series shared across validation and held-out origins."""

    lineup: dict[str, _Pooled]
    ids: tuple[str, ...]
    groups: list[tuple[str, ...]]
    shards: list
    schema: _ragged.Schema
    requested: abc.Sequence[int]
    weighted: bool
    schedule: dict[pd.Timestamp, pd.Timestamp]


def _prepare(
    data: Any,
    models: abc.Mapping[str, _Pooled],
    requested: abc.Sequence[int],
    windows: int,
    step: int | None,
    freq: str,
    known: abc.Sequence[str],
    sample_weight: str | None,
    static: abc.Sequence[str] = (),
) -> _Plan:
    """Normalizes each shard once and computes the release-aware schedule."""
    horizon = requested[-1]
    columns = _ragged.names(known)
    schema = _ragged.Schema(freq, columns, _ragged.names(static), (), ())
    lineup = _output.lineup(models)
    for model in lineup.values():
        distributed._validate(model)
    first = next(iter(lineup.values()))
    client = first.client
    workers = _workers(client, _dependencies()[0])
    count = first.partitions or workers
    for model in lineup.values():
        if model.client is not client or (model.partitions or workers) != count:
            raise ValueError(
                "Expected the same Dask client and partition count"
            )

    ids, parts = partitions.partition(data, client, count)
    groups = partitions.groups(ids, count)
    shards = [
        client.submit(
            folds.prepare,
            part,
            freq,
            columns,
            horizon,
            sample_weight,
            schema.static,
        )
        for part in parts
    ]
    schedule = _schedule(client, shards, horizon, windows, step)
    return _Plan(
        lineup,
        ids,
        groups,
        shards,
        schema,
        requested,
        sample_weight is not None,
        schedule,
    )


def _run(
    plan: _Plan,
    lineup: dict[str, _Pooled],
    schedule: dict[pd.Timestamp, pd.Timestamp],
    interval: int | None,
    max_history: int | None,
    level: float | None = None,
    calibration_window: int | None = None,
    before_predict: hooks.Before | None = None,
    after_predict: hooks.After | None = None,
) -> Any:
    """Runs a chronological block and always refits at its first origin."""
    client = next(iter(lineup.values())).client
    ids, groups, shards = plan.ids, plan.groups, plan.shards
    schema, requested = plan.schema, plan.requested
    horizon, freq = requested[-1], schema.freq
    forecasts = [[] for _ in shards]
    states = []
    for index, (origin, stop) in enumerate(schedule.items()):
        train = index == 0 or (interval is not None and index % interval == 0)
        batch = [
            client.submit(folds.window, shard, origin, stop, max_history, train)
            for shard in shards
        ]
        if train:
            fitted = {
                name: _fit(
                    model,
                    batch,
                    ids,
                    schema,
                    horizon
                    + len(
                        pd.date_range(
                            stop, origin, freq=_frequencies.rule(freq)
                        )
                    )
                    - 1,
                    stop,
                    plan.weighted,
                )
                for name, model in lineup.items()
            }
            states = [
                {
                    name: targets.replace(
                        local.subset(group), _reserved=frozenset()
                    )
                    for name, local in fitted.items()
                }
                for group in groups
            ]
        jobs = [
            client.submit(
                folds.predict,
                window,
                state,
                before_predict,
                after_predict,
                pure=False,
            )
            for window, state in zip(batch, states, strict=True)
        ]
        states = [client.submit(operator.itemgetter(0), job) for job in jobs]
        outputs = [client.submit(operator.itemgetter(1), job) for job in jobs]
        # Keep the number of outstanding training windows bounded. Surface
        # failures before scheduling any later refits or callback invocations.
        client.gather([client.submit(len, output) for output in outputs])
        for records, output in zip(forecasts, outputs, strict=True):
            records.append(output)
    result = _results(
        client,
        shards,
        forecasts,
        groups,
        list(lineup),
        horizon,
        level,
        calibration_window,
    )
    if len(requested) == horizon:
        return result
    return result[result["horizon"].isin(requested)]
