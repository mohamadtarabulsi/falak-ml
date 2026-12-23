# SPDX-License-Identifier: SUL-1.0
"""Complete calendar partitions and reconciliation of additive forecasts."""

from collections import abc

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import linalg

from falak_ml.forecast import _frequencies
from falak_ml.forecast import panel

_KEYS = ["unique_id", "ds"]


def boundaries(
    start: pd.Timestamp,
    end: pd.Timestamp,
    freq: str,
    *,
    limit: int | None = None,
) -> pd.DatetimeIndex:
    """Constructs a whole number of periods, including the exclusive end."""
    if not isinstance(freq, str) or not freq.strip():
        raise ValueError("freq must be a pandas frequency string")
    try:
        offset = _frequencies.rule(freq)
        if offset.n <= 0:
            raise ValueError("Expected a positive frequency")
        if limit is not None and isinstance(offset, _frequencies.FIXED):
            if (end.value - start.value) > limit * offset.nanos:
                raise ValueError("More target periods than source periods")
        dates = pd.date_range(start, end, freq=offset).as_unit("ns")
    except (ValueError, OverflowError) as error:
        raise ValueError(
            f"Invalid frequency or date range for {freq}"
        ) from error
    if len(dates) < 2 or dates[0] != start or dates[-1] != end:
        raise ValueError(f"Expected complete periods aligned with {freq}")
    return dates


def _buckets(fine: pd.DatetimeIndex, coarse: pd.DatetimeIndex) -> np.ndarray:
    """Maps each fine period to a single container with no split periods."""
    positions = fine.get_indexer(coarse)
    if (positions < 0).any() or positions[0] or positions[-1] != len(fine) - 1:
        raise ValueError("Every period must contain whole bottom periods")
    return np.repeat(np.arange(len(coarse) - 1), np.diff(positions))


def aggregate(source: panel.Panel, freq: str) -> pd.DataFrame:
    """Computes complete totals, dated when the last component is released."""
    fine = source.dates.append(pd.DatetimeIndex([source.next_date]))
    coarse = boundaries(fine[0], fine[-1], freq, limit=len(fine) - 1)
    index = _buckets(fine, coarse)
    if len(coarse) == len(fine):
        raise ValueError("Expected a coarser target frequency")
    frame = source.frame
    frame["ds"] = coarse.take(index[fine.get_indexer(frame["ds"])])
    totals = frame.groupby(_KEYS, as_index=False, observed=True).agg(
        y=("y", "sum"), available_at=("available_at", "max")
    )
    if not np.isfinite(totals["y"]).all():
        raise ValueError("Period totals exceeded numeric range")
    return totals


def check_totals(panels: abc.Mapping[str, panel.Panel], bottom: str) -> None:
    """Checks IDs, periods, values and publication times of supplied totals."""
    for freq, target in panels.items():
        if freq == bottom:
            continue
        totals = aggregate(panels[bottom], freq)
        truth = target.frame
        if not totals[_KEYS].equals(truth[_KEYS]):
            raise ValueError("All totals must cover the same IDs and periods")
        if not np.allclose(totals["y"], truth["y"], rtol=1e-9, atol=1e-9):
            raise ValueError(f"{freq} targets must equal sums from {bottom}")
        if (truth["available_at"] < totals["available_at"]).any():
            raise ValueError(f"{freq} totals precede a component release")


def _matrix(
    fine: pd.DatetimeIndex, coarse: pd.DatetimeIndex
) -> sparse.csr_matrix:
    n_fine = len(fine) - 1
    return sparse.csr_matrix(
        (np.ones(n_fine), (_buckets(fine, coarse), np.arange(n_fine))),
        shape=(len(coarse) - 1, n_fine),
    )


def _by_date(matrix: np.ndarray, periods: int) -> np.ndarray:
    """Stacks each series and model as an independent column."""
    return (
        matrix.reshape(-1, periods, matrix.shape[1])
        .transpose(1, 0, 2)
        .reshape(periods, -1)
    )


def _by_series(matrix: np.ndarray, models: int) -> np.ndarray:
    return (
        matrix.reshape(len(matrix), -1, models)
        .transpose(1, 0, 2)
        .reshape(-1, models)
    )


def reconcile(
    forecasts: abc.Mapping[str, np.ndarray],
    dates: abc.Mapping[str, pd.DatetimeIndex],
    bottom: str,
    method: str,
) -> dict[str, np.ndarray]:
    """Reconciles each model and series separately without using labels."""
    fine = dates[bottom]
    names = [freq for freq in dates if freq != bottom]
    totals = sparse.vstack([_matrix(fine, dates[name]) for name in names])
    values = _by_date(forecasts[bottom], len(fine) - 1)
    models = forecasts[bottom].shape[1]
    if method == "ols":
        coarse = np.vstack(
            [_by_date(forecasts[name], len(dates[name]) - 1) for name in names]
        )
        # Project onto the constraints totals @ fine = coarse. The dual
        # system has one row per aggregate instead of one per fine period.
        residual = coarse - totals @ values
        system = sparse.eye(len(coarse)) + totals @ totals.T
        correction = linalg.spsolve(system.tocsc(), residual)
        values = values + totals.T @ correction.reshape(coarse.shape)
    result = {bottom: _by_series(values, models)}
    sums = totals @ values
    if not np.isfinite(sums).all() or not np.isfinite(values).all():
        raise ValueError("Reconciliation exceeded numeric range")
    start = 0
    for name in names:
        stop = start + len(dates[name]) - 1
        result[name] = _by_series(sums[start:stop], models)
        start = stop
    return result
