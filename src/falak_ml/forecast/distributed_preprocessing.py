# SPDX-License-Identifier: SUL-1.0
"""Reuses worker-resident examples across distributed booster fits."""

from __future__ import annotations

from collections import abc
import dataclasses
import importlib
from typing import Any

import pandas as pd

from falak_ml.forecast import _distributed_direct as direct
from falak_ml.forecast import _distributed_fit as training
from falak_ml.forecast import _distributed_history as history
from falak_ml.forecast import _distributed_matrix as matrix
from falak_ml.forecast import _distributed_transforms as targets
from falak_ml.forecast import _global_design as design
from falak_ml.forecast import _ragged
from falak_ml.forecast import _sample_weights
from falak_ml.forecast.data import read_data
from falak_ml.forecast.distributed import FittedDistributed, _validate
from falak_ml.forecast.pooled import (
    _dependencies,
    _parameters,
    _Pooled,
    _workers,
)

# Mirror fit_distributed and fit_distributed_frame's training contracts.
# pylint: disable=protected-access


def _view(
    block: training._Block,
    names: tuple[str, ...],
    weighted: bool,
    *,
    meta: bool = False,
) -> pd.DataFrame:
    """Presents an isolated copy of one partition or its empty schema."""
    stop = 0 if meta else None
    keys = block.keys.iloc[:stop].copy()
    rows = block.rows[:stop]
    keys["target"] = rows[:, -1].copy()
    if weighted:
        keys["sample_weight"] = rows[:, 0].copy()
    features = pd.DataFrame(rows[:, int(weighted) : -1].copy(), columns=names)
    return pd.concat([keys, features], axis=1)


@dataclasses.dataclass
class PreparedDistributed:
    """Caches a single forecast origin's examples on a live Dask cluster.

    Call fit repeatedly to compare compatible boosters. Use a context
    manager or call close once done. Each fitted checkpoint can continue
    forecasting locally after the cluster has shut down.
    """

    _model: _Pooled
    _schema: _ragged.Schema
    _ids: tuple[str, ...]
    _plan: direct.Plan
    _origin: pd.Timestamp
    _names: tuple[str, ...]
    _blocks: list = dataclasses.field(repr=False)
    _matrix: tuple[matrix.Matrix, ...] | None = dataclasses.field(repr=False)

    @property
    def origin(self) -> pd.Timestamp:
        """Returns the first date after the common history end."""
        return self._origin

    @property
    def feature_names(self) -> tuple[str, ...]:
        """Returns the feature columns in estimator order."""
        return self._names

    @property
    def training_rows(self) -> tuple[int, ...]:
        """Counts eligible positive-weight examples for each booster."""
        return tuple(rows.count for rows in self._rows())

    def _rows(self) -> tuple[matrix.Matrix, ...]:
        """Requires an open cache before fitting or requesting rows."""
        if self._matrix is None:
            raise ValueError("Prepared distributed training data is closed")
        return self._matrix

    def to_frame(self) -> Any:
        """Returns eligible training rows as a partitioned Dask DataFrame.

        Actual uses the original units. Target includes transformations
        and scaling, before any booster-specific mean centering. Only
        feature_names are predictors. Rows retain their series partition
        even when mix_rows redistributes examples for training.
        """
        matrices = self._rows()
        rows = matrices[0]
        client = self._model.client
        _workers(client, _dependencies()[0])
        frames = importlib.import_module("dask.dataframe")
        blocks = [
            block
            for batch, table in zip(self._blocks, matrices, strict=True)
            for block, count in zip(batch, table.counts, strict=True)
            if count
        ]
        # Sending only the empty schema avoids materializing an inspection
        # copy of the entire panel for a small request such as head().
        meta = client.submit(
            _view, blocks[0], self._names, rows.weighted, meta=True
        ).result()
        view = importlib.import_module("dask").delayed(_view)
        with client.as_current():
            return frames.from_delayed(
                [view(block, self._names, rows.weighted) for block in blocks],
                meta=meta,
            )

    def fit(self, estimator: Any = None) -> FittedDistributed:
        """Fits a fresh booster without regenerating the examples.

        Args:
            estimator: Optional DaskLGBMRegressor, DaskXGBRegressor or
                DaskXGBRFRegressor template. Defaults to the original
                estimator. Its parameters are copied for the new fit.

        Returns:
            A portable forecaster with independent trees and lag state.
        """
        rows = self._rows()
        config = self._model
        if estimator is not None:
            config = dataclasses.replace(config, estimator=estimator)
        _workers(config.client, _dependencies()[0])
        learner = history._learner(config, None)
        local = direct.fit(
            config,
            learner,
            self._schema,
            self._ids,
            self.origin,
            self._plan,
            rows,
        )
        return FittedDistributed(local, config.client, config.partitions)

    def close(self) -> None:
        """Drops references to cached Dask tasks, leaving the client open."""
        self._matrix = None
        self._blocks = []

    def __enter__(self) -> PreparedDistributed:
        self._rows()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()


def preprocess_distributed(
    data: Any,
    model: _Pooled,
    *,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    horizon: int | abc.Sequence[int] = 1,
    sample_weight: str | None = None,
    as_of: str | pd.Timestamp | None = None,
) -> PreparedDistributed:
    """Validates a panel and prepares reusable Dask training matrices.

    Args:
        data: Dask or pandas DataFrame, or a local forecast data source.
            Histories may have unequal lengths but must end together.
        model: A distributed_model with a running synchronous Dask client.
        freq: Expected calendar frequency.
        known: Future covariates with release times in known_at.
        static: Numeric attributes fixed and known before each series begins.
        horizon: Forecast length or increasing direct leads.
        sample_weight: Optional nonnegative observation weight column.
        as_of: Optional expected first forecast date. Reject mismatched
            history ends instead of truncating the input.

    Returns:
        A live cache of eligible examples, with original row keys.
        Change the data, feature recipe or cutoff by preparing a new cache.
    """
    _validate(model)
    schedule = direct.plan(horizon, model)
    schema = _ragged.Schema(
        freq, _ragged.names(known), _ragged.names(static), (), ()
    )
    distributed, _, lightgbm = _dependencies()
    workers = _workers(model.client, distributed)
    matrix.check(_parameters(model.estimator, lightgbm))
    recipe = targets.configure(model)
    learner = history._learner(model, None)
    names = design.feature_names(learner, schema)
    if isinstance(data, importlib.import_module("dask.dataframe").DataFrame):
        ids, origin, build = history.worker_blocks(
            data,
            model,
            schema,
            None,
            learner,
            recipe,
            model.partitions or workers,
            sample_weight,
            as_of,
            include_keys=True,
        )
    else:
        source = read_data(data)
        frame = _sample_weights.align(
            source, schema.history(source), sample_weight
        )
        origin = history._common([history._origin(frame, freq)], as_of)
        ids = tuple(frame["unique_id"].unique())

        def build(lead):
            return training.local_blocks(
                frame,
                schema,
                model,
                learner,
                None,
                recipe,
                None,
                None,
                sample_weight,
                workers,
                include_keys=True,
                lead=lead,
            )

    cache = direct.prepare(model, schedule, sample_weight is not None, build)
    blocks, rows = zip(*cache, strict=True)
    return PreparedDistributed(
        model, schema, ids, schedule, origin, names, list(blocks), rows
    )
