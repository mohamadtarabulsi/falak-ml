# SPDX-License-Identifier: SUL-1.0
"""Matches quantile panels and estimates common weights by pinball loss."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd
from scipy import optimize
from scipy import sparse

from falak_ml.forecast import _blends_grid
from falak_ml.forecast import _distributions
from falak_ml.forecast import _lead_weights
from falak_ml.forecast import automatic


def _split(
    frame: pd.DataFrame, names: tuple[str, ...] | None
) -> dict[float, pd.DataFrame]:
    """Separates complete quantile levels from the selected forecasts."""
    if (
        not isinstance(frame, pd.DataFrame)
        or not frame.columns.is_unique
        or "model" not in frame
        or "quantile" not in frame
    ):
        raise ValueError("Expected named quantile predictions")
    if names is not None:
        frame = frame[frame["model"].isin(names)]
    _, levels = _distributions.labels(frame)
    return {
        level: frame[frame["quantile"] == level].drop(columns="quantile")
        for level in levels
    }


def align(
    future: pd.DataFrame,
    names: tuple[str, ...] | None,
    backtest: pd.DataFrame | None = None,
) -> tuple[_blends_grid.Panel, tuple[float, ...]]:
    """Checks the full grid at each level and matches metadata across levels."""
    upcoming = _split(future, names)
    past = {} if backtest is None else _split(backtest, names)
    if past and past.keys() != upcoming.keys():
        raise ValueError("Expected the same quantile levels across origins")
    panels = [
        _blends_grid.align(
            (frame,), names, (past[level],) if past else (), ragged=True
        )
        for level, frame in upcoming.items()
    ]
    first = panels[0]
    keys = first.rows.columns.drop("prediction")
    for panel in panels[1:]:
        if first.names != panel.names or not first.rows[keys].equals(
            panel.rows[keys]
        ):
            raise ValueError("Inconsistent grid or metadata across quantiles")
    points = np.stack([panel.points for panel in panels], axis=1)
    _distributions.check_crossing(points, "quantile")
    history = pd.concat(
        [
            panel.history.assign(quantile=level)
            for level, panel in zip(upcoming, panels)
        ],
        ignore_index=True,
    )
    return (
        dataclasses.replace(first, points=points, history=history),
        tuple(upcoming),
    )


class Evidence:
    """Selects released targets and computes each row's pinball coefficient."""

    def __init__(
        self,
        rows: pd.DataFrame,
        horizon_weight: abc.Sequence[float] | None,
        average: str,
    ):
        if not isinstance(average, str) or average not in ("micro", "macro"):
            raise ValueError("Expected average='micro' or 'macro'")
        weights = _lead_weights.row_weights(rows, horizon_weight)
        self._weights = (
            np.ones(len(rows), dtype=np.longdouble)
            if weights is None
            else weights.astype(np.longdouble)
        )
        self._series, ids = pd.factorize(rows["unique_id"])
        self._volume = []
        if average == "macro":
            # The WQL denominator spans all scored leads, even when weights
            # are fitted separately for each horizon. Store strict prefixes
            # so another lead's release can change a series' relative weight.
            release = rows["available_at"].to_numpy()
            eligible = (release < rows["origin"].max()) & (self._weights > 0)
            values = rows["actual"].to_numpy(dtype=np.longdouble)
            order = np.flatnonzero(eligible)
            order = order[np.argsort(release[order], kind="stable")]
            codes = self._series[order]
            boundaries = np.cumsum(np.bincount(codes, minlength=len(ids)))[:-1]
            grouped = order[np.argsort(codes, kind="stable")]
            for group in np.split(grouped, boundaries):
                volumes = np.abs(values[group]) * self._weights[group]
                self._volume.append(
                    (release[group], np.r_[0, volumes.cumsum()])
                )

    def select(
        self, released: np.ndarray, date: np.datetime64
    ) -> tuple[np.ndarray, np.ndarray]:
        """Drops unsupported leads and series with undefined WQL at issue."""
        active = released[self._weights[released] > 0]
        weights = self._weights[active]
        if self._volume and len(active):
            codes, index = np.unique(self._series[active], return_inverse=True)
            sums = []
            for code in codes:
                times, totals = self._volume[code]
                sums.append(totals[np.searchsorted(times, date, side="left")])
            denominator = np.asarray(sums)[index]
            keep = denominator > 0
            active = active[keep]
            weights = weights[keep] / denominator[keep]
        return active, weights


def fit(
    points: np.ndarray,
    actual: np.ndarray,
    levels: tuple[float, ...],
    sample_weight: np.ndarray | None = None,
) -> np.ndarray:
    """Fits convex weights shared by all levels to preserve monotonicity.

    For forecast minus actual error r and level q, pinball loss equals
    max(r, 0) - q*r. One nonnegative slack variable per target and level
    bounds the positive part. The simplex constraint makes r linear in the
    candidate weights, so the entire problem is a linear program.
    """
    size = points.shape[-1]
    if sample_weight is not None:
        points = points.astype(np.longdouble)
    errors = points - actual[:, None, None]
    if sample_weight is not None:
        # Pinball loss is positively homogeneous in the forecast error.
        errors *= sample_weight[:, None, None]
    residual = errors.reshape(-1, size)
    if (residual == residual[:, :1]).all():
        return np.full(size, 1 / size)
    residual /= np.max(np.abs(residual))
    # Where long double is as short as double, asking for no copy keeps the
    # long double type, which older solvers refuse.
    residual = residual.astype(np.float64)
    count = len(residual)
    quantiles = np.tile(levels, len(actual))
    result = optimize.linprog(
        c=np.r_[-quantiles @ residual, np.ones(count)],
        A_ub=sparse.hstack([residual, -sparse.eye(count)], format="csr"),
        b_ub=np.zeros(count),
        A_eq=np.r_[np.ones(size), np.zeros(count)][None, :],
        b_eq=[1.0],
        method="highs",
    )
    if not result.success:
        raise ValueError(f"Quantile optimization failed: {result.message}")
    weights = np.maximum(0, result.x[:size])
    return weights / weights.sum()


def predict(points: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Combines corresponding quantiles with one set of weights."""
    active = weights > 0
    flat = points.reshape(-1, len(weights))
    values = automatic.weighted_average(flat[:, active], weights[active])
    # Guard against numerical inversions at tied levels.
    return np.maximum.accumulate(values.reshape(points.shape[:2]), axis=1)
