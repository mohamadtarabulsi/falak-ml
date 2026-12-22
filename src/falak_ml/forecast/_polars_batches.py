# SPDX-License-Identifier: SUL-1.0
"""Collect the training rows of each lead from one table of features.

Arrays for the estimators are in column order. Linear models and most tree
libraries read one column at a time, and Polars stores columns too.
"""

from __future__ import annotations

from collections import abc
import dataclasses
from typing import TYPE_CHECKING

import numpy as np

from falak_ml.forecast import (
    _pooled,
    polars_alignment,
    _polars_complete,
    polars_input,
    polars_retained,
)
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl

    from falak_ml.forecast import polars_design

    Rows = abc.Iterator[tuple[int, pl.DataFrame | _pooled.Batch]]


def from_table(
    rows: pl.DataFrame, names: abc.Sequence[str], weight: str | None
) -> _pooled.Batch:
    """Copy one table of training rows."""
    weights = None
    if weight is not None:
        if not np.isfinite(rows[weight].sum()):
            raise ValueError("Total sample_weight exceeds numeric range")
        weights = rows[weight].to_numpy(writable=True)
    features = rows.select(names).to_numpy(order="fortran", writable=True)
    targets = rows["y"].to_numpy(writable=True)
    return _pooled.Batch(features, targets, [], weights)


def _matrix(
    table: pl.DataFrame, rows: np.ndarray, names: abc.Sequence[str], spare: int
) -> np.ndarray:
    """Move the features of some rows to a matrix with spare rows at the end.

    The matrix has one row per column of the estimator input. This empties
    the table, so that no feature is stored twice.
    """
    matrix = np.empty((len(names) + spare, len(rows)))
    index = _library("polars").Series(rows)
    for position, name in enumerate(names):
        matrix[position] = table.drop_in_place(name).gather(index).to_numpy()
    return matrix


def _copy(
    matrix: np.ndarray, columns: np.ndarray | None, target: np.ndarray
) -> None:
    """Copy some or all columns of a matrix."""
    if columns is None:
        target[:] = matrix
    else:
        # Row numbers are valid, and the default mode would need a buffer.
        matrix.take(columns, axis=1, out=target, mode="clip")


@dataclasses.dataclass(frozen=True)
class Arrays(_pooled.Batch):
    """Training rows without a table, and the IDs of the series they show."""

    ids: pl.Series | None = None


def _arrays(
    design: polars_design.Design,
    matrix: np.ndarray,
    pairs: polars_alignment.Pairs,
    leads: abc.Sequence[int],
) -> Rows:
    """Select the rows of each lead from one matrix of features.

    Leads differ only in their rows, targets and date features here.
    """
    calendar = [] if design.calendar is None else list(design.calendar)
    dates = [values.to_numpy() for values in calendar]
    y = design.panel.frame["y"].to_numpy()
    starts = polars_alignment.first_rows(design.panel.frame["step"].to_numpy())
    names = design.panel.frame["unique_id"].gather(starts)
    width = len(design.names)
    for lead in leads:
        chosen = pairs.lead(lead)
        steps = chosen.steps + (lead - 1)
        if not steps.size:
            raise ValueError(f"No released training examples at lead {lead}")
        inputs = matrix
        # An estimator may overwrite its input, but not that of a later lead.
        if lead != leads[-1] or chosen.rows is not None:
            inputs = np.empty((len(matrix), len(steps)))
            _copy(matrix[:width], chosen.rows, inputs[:width])
        for position, values in enumerate(dates, width):
            values.take(steps, out=inputs[position], mode="clip")
        # A series without rows has no row number between its bounds.
        bounds = chosen.origins.searchsorted(starts.astype(np.uint32))
        shown = np.diff(bounds, append=len(steps)) > 0
        batch = Arrays(
            inputs.T, y.take(chosen.origins), [], ids=names.filter(shown)
        )
        # Keep only the arrays that the estimator receives.
        if lead == leads[-1]:
            matrix = pairs = None
        chosen = steps = inputs = None
        yield lead, batch
        batch = None


def _table(
    design: polars_design.Design, rows: pl.DataFrame, lead: int, origin: int
) -> pl.DataFrame:
    """Add dates, partitions and weights to the training rows of a lead."""
    engine = _library("polars")
    plan, panel, weight = design.plan, design.panel, design.sample_weight
    known = plan.fields.known
    places = rows["step"].cast(engine.get_index_type())
    rows = rows.with_columns(panel.dates.gather(places))
    if known:
        rows = plan.mask(rows, lead=lead)
        if dict(plan.known_by_horizon).get(lead, known):
            rows = polars_alignment.planned(rows, known, lead)
    if plan.lags.partitions and rows.height:
        history = polars_retained.history(plan, panel, origin)
        rows = plan.lags.match(history, rows).drop_nulls(design.names)
    if rows.is_empty():
        raise ValueError(f"No released training examples at lead {lead}")
    if design.calendar is not None:
        rows = rows.hstack(design.calendar[rows["step"] + (lead - 1)])
    if weight is not None:
        rows = rows.with_columns(
            polars_input.training_weights(rows[weight], lead)
        )
    if plan.strategy == "stacked":
        rows = rows.with_columns(horizon=engine.lit(lead, engine.Int64))
    return rows


def _tables(
    design: polars_design.Design,
    table: pl.DataFrame,
    pairs: polars_alignment.Pairs,
    leads: abc.Sequence[int],
) -> Rows:
    """Select the rows of each lead from the table of features."""
    known = design.plan.fields.known
    selected = ["y", *known, *(["known_at"] if known else [])]
    if design.sample_weight is not None:
        selected.append(design.sample_weight)
    origin, frame = pairs.origin, design.panel.frame
    for lead in leads:
        last = lead == leads[-1]
        features = table if last else table.clone()
        chosen = pairs.lead(lead)
        rows = [polars_alignment.training(features, frame, selected, chosen)]
        chosen = features = None
        if last:
            table = pairs = None
        # Keep no reference, so that the caller can free the table.
        yield lead, _table(design, rows.pop(), lead, origin)


def _stacked(tables: Rows) -> Rows:
    """Pool the rows of all leads in one table."""
    yield 1, _library("polars").concat([rows for _, rows in tables])


def _source(
    design: polars_design.Design,
    origin: int,
    features: polars_alignment.FeatureTable | _polars_complete.Complete,
    arrays: bool,
) -> tuple[pl.DataFrame | np.ndarray, polars_alignment.Pairs]:
    """Return a table or matrix of features and the panel rows they match."""
    if isinstance(features, _polars_complete.Complete):
        if arrays:
            return features.matrix, features.pairs
        return features.table(design.names), features.pairs
    pairs = polars_alignment.pairs(
        features,
        design.panel.frame,
        origin,
        design.plan.max_history,
        design.names,
    )
    # The clone shares its columns, so taking them out frees their memory
    # unless other origins need the features again.
    table = features.rows.clone()
    if not arrays:
        return table, pairs
    spare = len(design.plan.dates.names)
    matrix = _matrix(table, pairs.rows, design.names, spare)
    return matrix, dataclasses.replace(pairs, rows=None)


def batches(
    design: polars_design.Design,
    origin: int,
    features: polars_alignment.FeatureTable | _polars_complete.Complete,
    *,
    arrays: bool = False,
) -> Rows:
    """Generate direct, pooled multi-lead or one-step training sets.

    With arrays, rows without covariates, partitions or weights skip the
    table and arrive ready for an estimator.
    """
    plan = design.plan
    stacked = plan.strategy == "stacked"
    leads = (1,) if plan.strategy == "recursive" else plan.training_leads
    special = design.sample_weight or plan.fields.known or plan.lags.partitions
    arrays = arrays and not special and not stacked
    source, pairs = _source(design, origin, features, arrays)
    select = _arrays if arrays else _tables
    rows = select(design, source, pairs, leads)
    return _stacked(rows) if stacked else rows
