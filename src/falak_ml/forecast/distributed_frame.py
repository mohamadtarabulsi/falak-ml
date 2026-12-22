# SPDX-License-Identifier: SUL-1.0
"""Fits a portable global booster directly from partitioned Dask tables."""

from collections import abc
from typing import Any

import pandas as pd

from falak_ml.forecast import _distributed_history as history
from falak_ml.forecast import _ragged
from falak_ml.forecast.distributed import FittedDistributed, _validate
from falak_ml.forecast.pooled import _Pooled


def fit_distributed_frame(
    data: Any,
    model: _Pooled,
    *,
    freq: str = "D",
    known: abc.Sequence[str] = (),
    static: abc.Sequence[str] = (),
    horizon: int | abc.Sequence[int] = 1,
    sample_weight: str | None = None,
    as_of: str | pd.Timestamp | None = None,
) -> FittedDistributed:
    """Fits on complete series assembled on Dask workers.

    Args:
        data: Dask DataFrame of observed targets. Series may start on
            different dates and span partitions but must end together.
        model: A distributed_model with a running synchronous client.
        freq: Pandas calendar frequency.
        known: Numerical target-date covariates released at known_at.
        static: Numeric attributes fixed and known before each series begins.
        horizon: Forecast length or increasing direct leads.
        sample_weight: Optional nonnegative weight column for training.
        as_of: Optional expected forecast origin. The first date after the
            common history end must equal it. No rows are silently truncated.

    Returns:
        A portable fitted model. Only ID metadata, aggregate statistics,
        bounded per-series lag state and trees are returned to the client.
    """
    _validate(model)
    schema = _ragged.Schema(
        freq, _ragged.names(known), _ragged.names(static), (), ()
    )
    local = history.fit_workers(
        data, model, schema, horizon, sample_weight=sample_weight, as_of=as_of
    )
    return FittedDistributed(local, model.client, model.partitions)
