# SPDX-License-Identifier: SUL-1.0
"""Join changing group assignments to earlier published panel values."""

from __future__ import annotations

import numpy as np
import pandas as pd

from falak_ml.forecast.data import _library
from falak_ml.forecast.partitioned import _Partition


def _codes(rows, keys):
    """Encode the union of history and queried keys, including unseen groups."""
    pl = _library("polars")

    if not keys:
        return np.zeros(len(rows), dtype=np.int64)
    return (
        rows.select(pl.struct(*keys).rank("dense"))
        .to_series()
        .to_numpy()
        .astype(np.int64)
        - 1
    )


def _releases(history, start, size, issue):
    """Require assignment disclosure for every potential contributing series."""
    pl = _library("polars")

    stamps = history["known_at"].cast(pl.Int64).to_numpy()
    if issue is None:
        calendar = np.unique(history["ds"].cast(pl.Int64).to_numpy())
        known = np.searchsorted(calendar, stamps, side="right")
    else:
        known = np.where(stamps < issue, 0, size + 1)
    return known, np.maximum(known, history["release"].to_numpy() - start)


def _inputs(pool, history, rows):
    """Index the queried partitions within their stable parent groups."""
    pl = _library("polars")

    keys = ("unique_id",) if pool.local else pool.groups
    fields = (*keys, *pool.partitions)
    queries = rows
    if keys and not pool.local and not set(keys).issubset(rows.columns):
        static = history.select("unique_id", *keys).unique()
        queries = rows.join(
            static, on="unique_id", how="left", maintain_order="left"
        )
    both = pl.concat(
        [history.select(*fields), queries.select(*fields)],
        how="vertical_relaxed",
    )
    return _codes(both, keys), _codes(both, fields)


def features(pool, history, rows, step, issue):
    """Evaluate the same partition windows used by grouped pandas forecasts."""
    n = len(history)
    parent, bucket = _inputs(pool, history, rows)
    start = history["step"].min()
    size = history["step"].max() - start + 1
    tick = history["step"].to_numpy() - start
    known, release = _releases(history, start, size, issue)
    due = np.zeros((parent.max() + 1, size + 1), dtype=np.int64)
    np.maximum.at(due, (parent[:n], tick), known)
    source = pd.DataFrame(
        dict(
            tick=tick,
            bucket=bucket[:n],
            release=release,
            value=history["y"].to_numpy(),
        )
    )
    if pool.time_agg:
        source = source.groupby(
            ["tick", "bucket"], as_index=False, sort=False
        ).agg({"value": pool.time_agg, "release": "max"})
    query = (
        rows["step"].to_numpy() - start
        if step is None
        else np.full(len(rows), step - start, dtype=np.int64)
    )
    # Pandas rolling indexers require at least as many output rows as input.
    pad = max(0, len(source) - len(rows))
    query = np.pad(query, (0, pad), mode="edge")
    design = _Partition(
        tick=query,
        parent=np.pad(parent[n:], (0, pad), mode="edge"),
        bucket=np.pad(bucket[n:], (0, pad), mode="edge"),
        known=np.zeros_like(query),
        cutoff=query,
        due=due,
        source=source,
    )
    computed = design.features(pool.shared.transforms, pool.local)
    pl = _library("polars")

    return pl.DataFrame(
        {
            name: computed[key][: len(rows)]
            for key, name in zip(pool.shared.names, pool.names, strict=True)
        },
        nan_to_null=True,
    )
