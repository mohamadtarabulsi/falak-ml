# SPDX-License-Identifier: SUL-1.0
"""Visualize additive forecast explanations on the original target scale."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _validation
from falak_ml.forecast.diagnostic_plots import (
    _figure,
    _title,
    _SERIES,
    _INK,
    _ACCENT,
)
from falak_ml.forecast.shapley import Shapley

_KEYS = ["unique_id", "origin", "ds", "horizon"]


def _normalize(values: pd.DataFrame | Shapley) -> pd.DataFrame:
    """Makes refit and frozen-model attributions share one set of labels."""
    if isinstance(values, Shapley):
        keys = ["model", *_KEYS]
        frame = values.contributions.merge(
            values.predictions[keys + ["baseline", "prediction", "residual"]],
            on=keys,
            how="outer",
            validate="many_to_one",
        ).rename(
            columns={
                "group": "feature",
                "baseline": "base_value",
                "residual": "additivity_error",
            }
        )
    elif isinstance(values, pd.DataFrame):
        frame = values.copy()
    else:
        raise TypeError("Expected a Shapley result or a table of contributions")
    numbers = ["contribution", "base_value", "prediction"]
    keys = [*_KEYS, "feature"]
    if "additivity_error" in frame:
        numbers.append("additivity_error")
    keys.extend(col for col in ("model", "role") if col in frame)
    if (
        not frame.columns.is_unique
        or not set(keys + numbers).issubset(frame)
        or frame.empty
        or frame[keys].isna().any().any()
    ):
        raise ValueError("Expected complete attribution rows with labels")
    for name in numbers:
        frame[name] = frame[name].astype(float)
        if not np.isfinite(frame[name]).all():
            raise ValueError("Contributions and predictions must be finite")
    if "role" in frame:
        frame["feature"] = frame["role"] + " / " + frame["feature"]
    return frame


def _table(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Checks every forecast before ranking, grouping or dropping features."""
    if rows.duplicated(_KEYS + ["feature"]).any():
        raise ValueError("Duplicate contribution for one feature and forecast")
    grouped = rows.groupby(_KEYS, observed=True)
    fields = ["base_value", "prediction"]
    if "additivity_error" in rows:
        fields.append("additivity_error")
    if grouped[fields].nunique().gt(1).any().any():
        raise ValueError(
            "Inconsistent baseline, prediction or additivity error"
        )
    forecasts = grouped[fields].first()
    effects = rows.pivot(index=_KEYS, columns="feature", values="contribution")
    effects = effects.reindex(forecasts.index)
    if effects.isna().any().any():
        raise ValueError("Each forecast needs the same set of features")
    with np.errstate(over="ignore", invalid="ignore"):
        total = forecasts.base_value + effects.sum(axis=1)
        total += forecasts.get("additivity_error", 0.0)
    if not np.allclose(total, forecasts.prediction, rtol=1e-7, atol=1e-8):
        raise ValueError("Contributions do not reproduce the forecast")
    return effects, forecasts


def _rank(
    effects: pd.DataFrame, forecasts: pd.DataFrame, top: int, summary: bool
):
    """Returns signed local effects or mean absolute effects per forecast."""
    if summary:
        bars = effects.abs().mean()
        label = f"Mean absolute contribution over {len(effects)} forecasts"
        count = len(effects.index.unique("unique_id"))
        title = f"{count} series"
    else:
        if len(effects) != 1:
            raise ValueError("Select one forecast or set aggregate=True")
        key, origin, day, lead = effects.index[0]
        row = forecasts.iloc[0]
        title = f"{key}  ·  {day}  ·  lead {lead}  ·  origin {origin}"
        label = (
            f"Contribution in target units   |   baseline {row.base_value:.6g}"
            f"   |   forecast {row.prediction:.6g}"
        )
        bars = effects.iloc[0]
    ordered = bars.abs().sort_values(ascending=False, kind="stable")
    values = list(bars.loc[ordered.index[:top]])
    names = list(ordered.index[:top])
    if len(ordered) > top:
        names.append(f"Other features ({len(ordered) - top})")
        values.append(bars.loc[ordered.index[top:]].sum())
    if "additivity_error" in forecasts:
        residuals = forecasts.additivity_error
        names.append("Additivity error")
        values.append(residuals.abs().mean() if summary else residuals.iloc[0])
    return names, values, title, label


def plot_contributions(
    values: pd.DataFrame | Shapley,
    *,
    unique_id: str | None = None,
    horizon: int | None = None,
    origin: Any = None,
    model: str | None = None,
    aggregate: bool = False,
    top: int = 12,
) -> Any:
    """Plots one forecast breakdown or ranks inputs across forecasts.

    Args:
        values: Output of shap_values, neural_shap_values or shapley.
        unique_id: Optional series filter.
        horizon: Optional lead filter.
        origin: Optional forecast origin filter in UTC.
        model: Selects a model when named, labels an unnamed model otherwise.
        aggregate: Average absolute values, weighting every forecast equally.
        top: Number of features to show before grouping the rest.

    Returns:
        A Matplotlib figure. All contributions are in target units.
    """
    top = _validation.positive(top, "top")
    if not isinstance(aggregate, bool):
        raise TypeError("aggregate must be boolean")
    rows = _normalize(values)
    if unique_id is not None:
        rows = rows[rows.unique_id == unique_id]
    if horizon is not None:
        rows = rows[rows.horizon == _validation.positive(horizon, "horizon")]
    if origin is not None:
        rows = rows[
            rows.origin == pd.to_datetime(origin, utc=True).tz_localize(None)
        ]
    if "model" in rows:
        if model is not None:
            rows = rows[rows.model == model]
        elif rows.model.nunique() != 1:
            raise ValueError("Select one model")
        if not rows.empty:
            model = rows.model.iloc[0]
    if rows.empty:
        raise ValueError("No forecast matches these filters")
    effects, forecasts = _table(rows)
    names, values_, title, label = _rank(effects, forecasts, top, aggregate)
    figure = _figure(1)
    figure.set_size_inches(10, 1.6 + 0.34 * len(names))
    axis = figure.axes[0]
    colors = [_SERIES if value >= 0 else _ACCENT for value in values_]
    positions = np.arange(len(names))
    axis.barh(positions, values_, color=colors)
    axis.set_yticks(positions, names, parse_math=False)
    axis.invert_yaxis()
    axis.axvline(0, color=_INK, lw=0.8)
    axis.set_xlabel(label)
    _title(axis, f"{model}  ·  {title}" if model else title)
    return figure
