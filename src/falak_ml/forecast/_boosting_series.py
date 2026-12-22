# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Nixtla MLForecast 1.1.0, Apache License 2.0.
# Source: mlforecast/lgb_cv.py (_mape and _rmse).
# Modified to scale errors and weights, reject undefined ratios and support
# lead weights inside each series, with a shared reduction across engines.
"""Series-level validation losses for staged multi-step forecasting."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _lead_weights

SeriesMetric = str | abc.Callable[..., float]


def _average(loss, ids, weight_series, leads):
    """Average within each series, then combine series by total mass."""
    if leads is None:
        by_id = loss.groupby(ids, observed=True).mean()
    else:
        # Normalize within each series. A series may lack an entire lead
        # after filtering rows with zero sample weight.
        lead = pd.Series(leads, index=ids.index)
        lead = lead / lead.groupby(ids, observed=True).transform("max")
        totals = lead.groupby(ids, observed=True).sum()
        by_id = (loss * lead).groupby(ids, observed=True).sum() / totals
    if weight_series is None:
        return by_id.mean()
    weight_series = weight_series / weight_series.max()
    w_by_id = weight_series.groupby(ids, observed=True).sum()
    return (by_id * w_by_id).sum() / w_by_id.sum()


def _mape(errors, actual, ids, weight_series, leads):
    """Compute mean absolute percentage error as a ratio."""
    if (actual == 0).any():
        raise ValueError("Series MAPE requires nonzero validation targets")
    with np.errstate(over="ignore"):
        ratios = errors / actual.abs()
    if not np.isfinite(ratios).all():
        raise ValueError("Series MAPE exceeded numeric range")
    scale = ratios.max() or 1.0
    value = _average(ratios / scale, ids, weight_series, leads)
    return np.clip(value, 0, 1) * scale


def _rmse(errors, ids, weight_series, leads):
    """Take the square root only after combining the series MSE values."""
    scale = errors.max() or 1.0
    sq_err = (errors / scale) ** 2
    weighted_mse = _average(sq_err, ids, weight_series, leads)
    return np.sqrt(np.clip(weighted_mse, 0, 1)) * scale


@dataclasses.dataclass(frozen=True)
class SeriesLoss:
    """Keep ID-aware callbacks distinct from array-only validation metrics."""

    metric: SeriesMetric

    def __post_init__(self):
        if not callable(self.metric) and (
            not isinstance(self.metric, str)
            or self.metric not in ("mape", "rmse")
        ):
            raise ValueError(
                "Use 'mape', 'rmse' or a callable as series_metric"
            )

    @property
    def key(self) -> str:
        """Return the history column minimized during early stopping."""
        if callable(self.metric):
            return "validation_custom"
        return "validation_" + self.metric

    def evaluate(self, rows, errors, weights, horizon_weight):
        """Evaluate once per origin, with aligned vectors and private copies."""
        if callable(self.metric):
            args = (
                rows[name].reset_index(drop=True).copy()
                for name in ("actual", "prediction", "unique_id", "ds")
            )
            if weights is None:
                return self.metric(*args)
            return self.metric(*args, weight_series=pd.Series(weights.copy()))

        ids = rows["unique_id"]
        examples = rows.get("sample_weight")
        leads = _lead_weights.row_weights(rows, horizon_weight)
        values = pd.Series(errors, index=rows.index)
        if self.metric == "mape":
            return _mape(values, rows["actual"], ids, examples, leads)
        return _rmse(values, ids, examples, leads)
