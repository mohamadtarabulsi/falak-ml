# SPDX-License-Identifier: SUL-1.0
"""Ranges from the errors of all series, measured in units of each series."""

import dataclasses
import math
import statistics

import numpy as np
import pandas as pd

# Strength of the common error size against the errors of one series.
PRIOR = 2.0
# The last errors count most. This many windows halve the weight.
HALF_LIFE = 10.0
# Errors before a forecast exists are smaller than those it makes.
_GROWTH = 1.3
# Errors of one forecast move together, so a window counts as at most three.
DISTINCT = 3
# Limits in units of a normal error. They matter for few or odd errors only.
_WIDEST = 1.5
_NARROWEST = 1.2
_TAIL = 0.8


@dataclasses.dataclass(frozen=True)
class _Errors:
    """Signed errors of one model by series, window and step.

    Attributes:
        values: Actual minus forecast, or NaN where an outcome is missing.
        apart: For each step, the pairs of windows without a common date.
    """

    values: np.ndarray
    apart: np.ndarray


def moves_of(history: pd.DataFrame, ids: pd.Index) -> pd.Series:
    """Returns the mean absolute change from row to row of each series."""
    moves = history.groupby("unique_id", sort=False)["y"].diff().abs()
    means = moves.groupby(history["unique_id"]).mean()
    return means.reindex(ids).astype(float)


def _grid(rows: pd.DataFrame, ids: pd.Index, steps: int) -> _Errors:
    """Arranges the errors of one model. Some steps may have none."""
    window, origins = pd.factorize(rows["origin"], sort=True)
    step = rows["horizon"].to_numpy() - 1
    shape = (len(ids), len(origins), steps)
    values = np.full(shape, np.nan)
    errors = (rows["actual"] - rows["prediction"]).to_numpy(dtype=float)
    values[ids.get_indexer(rows["unique_id"]), window, step] = errors
    ends = rows.groupby([step, window])["ds"].max().unstack()
    ends = ends.reindex(range(steps)).ffill().bfill().to_numpy()
    starts = np.asarray(origins)
    later = starts[None, None, :] > ends[:, :, None]
    return _Errors(values, later | later.transpose(0, 2, 1))


def _sizes(size, base, apart) -> tuple[np.ndarray, np.ndarray]:
    """Returns the error size to expect next, and at each past window.

    A window is measured by the other windows alone. Its own error would
    make it look normal.
    """
    count = size.shape[1]
    seen = np.isfinite(size)
    ratios = (size / base[:, None])[seen]
    usual = _GROWTH * np.median(ratios) if ratios.size else _GROWTH
    prior = PRIOR * np.maximum(usual * base, 1e-9)
    weights = 0.5 ** (np.arange(count - 1, -1, -1) / HALF_LIFE)
    size = np.where(seen, size, 0.0) * weights
    seen = seen * weights
    ahead = (size.sum(axis=1) + prior) / (seen.sum(axis=1) + PRIOR)
    others = apart.astype(float)
    past = (size @ others.T + prior[:, None]) / (seen @ others.T + PRIOR)
    return ahead, past


def place(count: int, probability: float, distinct: int) -> int:
    """Returns the position of the ratio that a share of them stays below."""
    rank = (distinct + 1) * probability / distinct
    return min(int(np.ceil(rank * count)), count) - 1


def limited(found: float, probability: float, distinct: int) -> float:
    """Keeps a ratio from few or odd errors near that of a normal error."""
    if probability < _TAIL:
        return found
    normal = statistics.NormalDist().inv_cdf(probability)
    normal /= math.sqrt(2 / math.pi)
    found = min(found, _WIDEST * normal)
    few = (distinct + 1) * probability > distinct
    return max(found, _NARROWEST * normal) if few else found


def _multiplier(ratios: np.ndarray, probability: float, distinct: int) -> float:
    """Returns the ratio that a share of the outcomes stays below."""
    index = place(len(ratios), probability, distinct)
    found = float(np.partition(ratios, index)[index])
    return limited(found, probability, distinct)


def base_sizes(errors: np.ndarray, moves: np.ndarray) -> np.ndarray:
    """Fills in the size of series that never move or are new."""
    count = np.isfinite(errors).sum(axis=(1, 2))
    own = np.nansum(np.abs(errors), axis=(1, 2)) / np.maximum(count, 1)
    base = np.where(moves > 0, moves, own)
    known = base[base > 0]
    return np.where(base > 0, base, np.median(known) if len(known) else 1.0)


def _model(rows, targets, moves, requests) -> tuple[np.ndarray, int]:
    """Computes the offsets for one model."""
    ids = moves.index
    steps = int(max(rows["horizon"].max(), targets["horizon"].max()))
    errors = _grid(rows, ids, steps)
    base = base_sizes(errors.values, moves.to_numpy())
    ahead, ratios = [], []
    for step, apart in enumerate(errors.apart):
        values = errors.values[:, :, step]
        size, past = _sizes(np.abs(values), base, apart)
        ahead.append(size)
        ratios.append((values / past)[np.isfinite(values)])
    ratios = np.concatenate(ratios)
    seen = rows["horizon"].nunique()
    distinct = max(1, len(ratios) * min(seen, DISTINCT) // seen)
    size = np.array(ahead)[
        targets["horizon"].to_numpy() - 1,
        ids.get_indexer(targets["unique_id"]),
    ]
    factors = [
        (
            -_multiplier(-ratios, 1 - float(share), distinct)
            if lower
            else _multiplier(ratios, float(share), distinct)
        )
        for share, lower in requests
    ]
    return np.multiply.outer(size, factors), len(ratios)


def offsets(source, targets, history, requests):
    """Returns what to add to each forecast for the requested shares.

    Args:
        source: Past forecasts with outcomes, for one or more models.
        targets: Forecasts to widen into a range.
        history: Observed rows of every series in targets.
        requests: Pairs of a probability and whether it is a lower tail.

    Returns:
        One row per target and one column per request, and the number of
        errors behind each row.
    """
    ids = pd.Index(targets["unique_id"].unique())
    ids = ids.union(source["unique_id"].unique(), sort=False)
    moves = moves_of(history, ids)
    result = np.empty((len(targets), len(requests)))
    counts = np.empty(len(targets), dtype=int)
    models = dict(list(source.groupby("model", sort=False)))
    for name, places in targets.groupby("model", sort=False).indices.items():
        found = _model(models[name], targets.iloc[places], moves, requests)
        result[places], counts[places] = found
    order = np.argsort([float(share) for share, _ in requests])
    result[:, order] = np.maximum.accumulate(result[:, order], axis=1)
    return result, counts
