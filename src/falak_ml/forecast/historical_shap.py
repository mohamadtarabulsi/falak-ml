# SPDX-License-Identifier: SUL-1.0
"""Explains held-out forecasts from a fixed regression across issue dates."""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _input_scales as input_scales
from falak_ml.forecast import _ragged
from falak_ml.forecast import _validation
from falak_ml.forecast import contribution_plots
from falak_ml.forecast.data import DataSource
from falak_ml.forecast.diagnostic_plots import _figure, _title
from falak_ml.forecast.fitted import FittedRegression, PreparedRegression
from falak_ml.forecast.shap_values import (
    _Features,
    _explain,
    _games,
    _validate,
)

# Keep forecasting, update and explanation paths on the fitted schema.
# pylint: disable=protected-access


def _holdout(fitted, data):
    """Checks the aligned continuation, including unchanged static features."""
    schema = input_scales.supplied(fitted._schema)
    frame, _ = _ragged.checked_history(
        data,
        schema.freq,
        schema.known,
        schema.static,
        tuple(fitted.categories),
        schema.past,
    )
    grouped = frame.groupby("unique_id", sort=False)
    if (
        tuple(grouped.groups) != tuple(fitted._ids)
        or not grouped.ds.min().eq(fitted.origin).all()
        or grouped.size().nunique() != 1
    ):
        raise ValueError(
            "Expected every fitted ID from fitted origin through a common end"
        )
    for name, labels in fitted.categories.items():
        frame[name] = pd.Categorical(frame[name], categories=labels).codes
    static = schema.fixed(grouped.head(1))
    past = len(fitted._schema.past)
    if not np.array_equal(static, fitted._context.extra[:, past:]):
        raise ValueError("Expected unchanged static features")
    return input_scales.extend(fitted._schema, frame)


def _origins(fitted, frame, requested, windows, step):
    """Advances the copied state through the common released prefix only."""
    releases = frame.groupby("ds")["released_at"].max()
    dates = releases.index
    stop = len(dates) - requested[-1]
    first = stop - (windows - 1) * step
    if first < 0:
        raise ValueError(
            "Insufficient holdout dates for windows, horizon and step"
        )
    state = dataclasses.replace(fitted)
    for pos in range(first, stop + 1, step):
        issue = dates[pos]
        released = int(releases.searchsorted(issue, side="left"))
        if state.origin < dates[released]:
            mask = frame.ds.between(
                state.origin, dates[released], inclusive="left"
            )
            state._advance(frame[mask])
        bridge = pos - released
        leads, targets = state._grid(requested[-1] + bridge)
        if not all(lead + bridge in leads for lead in requested):
            raise ValueError("Missing fitted leads for delayed observations")
        yield state, issue, bridge, leads, targets


def _forecast(state, issue, leads, targets, frame):
    """Captures the actual designs while checking features at the issue date."""
    inputs = state._keys(targets)
    if state._schema.known:
        future = frame[frame.ds.isin(targets)].drop(columns="y")
        inputs = state._schema.future(future, inputs, issue, leads)
    designs = []

    def capture(rows):
        designs.append(rows.copy())
        return rows

    forecasts = state._predict_frame(inputs, leads, targets, capture)
    if state._model.strategy != "direct":
        designs = [pd.concat(designs)]
    return forecasts, designs


def historical_shap_values(
    fitted: FittedRegression,
    background: PreparedRegression,
    data: DataSource,
    horizon: int | None = None,
    *,
    windows: int = 3,
    step: int = 1,
    max_background: int = 64,
    permutations: int = 128,
    seed: int = 0,
) -> pd.DataFrame:
    """Explains forecasts across a holdout without refitting the estimators.

    Args:
        fitted: A fitted regression frozen before the first holdout date.
        background: Its original prepared training design.
        data: Complete held-out observations beginning at fitted.origin,
            with the fitted features and any available_at or known_at times.
        horizon: Maximum requested issue-relative lead. Leave extra fitted
            leads for delays with direct and stacked estimators.
        windows: Number of issues, ending at the last complete window.
        step: Distance between successive issues in calendar steps.
        max_background: Maximum positive-weight training rows per estimator.
        permutations: Sampled feature orders for large generic estimators.
        seed: Nonnegative seed for sampling rows and orders.

    Returns:
        One row per issue, series, requested lead and feature, including
        the actual outcome. The model_horizon includes the release delay.
        Add contributions to a single base_value to recover prediction.

    Raises:
        ValueError: For misaligned data, late inputs, invalid settings,
            unavailable model leads or inconsistent additive explanations.
    """
    _validate(fitted, background, seed)
    count = _validation.positive(windows, "windows")
    stride = _validation.positive(step, "step")
    requested, _ = fitted._grid(horizon)
    frame = _holdout(fitted, data)
    features = _Features.from_model(fitted)
    games = _games(
        fitted, background, features, max_background, permutations, seed
    )
    cache = []
    results = []
    for state, issue, bridge, leads, targets in _origins(
        fitted, frame, requested, count, stride
    ):
        forecasts, designs = _forecast(state, issue, leads, targets, frame)
        for i, design in enumerate(designs):
            if i == len(cache):
                cache.append(next(games))
            keep = design.index.get_level_values("horizon") - bridge
            rows = design[keep.isin(requested)]
            if rows.empty:
                continue
            result = _explain(state, features, forecasts, rows, cache[i])
            result["origin"] = issue
            result["model_horizon"] = result.horizon
            result["horizon"] -= bridge
            results.append(result)
    keys = ["unique_id", "ds"]
    actual = frame[keys + ["y", "available_at"]].rename(columns={"y": "actual"})
    return (
        pd.concat(results)
        .sort_values(["origin", "unique_id", "horizon"], kind="stable")
        .merge(actual, on=keys, validate="many_to_one")
    )


def _offsets(values):
    """Stacks near-coincident points deterministically around each feature."""
    scale = np.abs(values).max()
    bins = np.round(50 * values / scale) if scale else values
    groups = pd.Series(bins).groupby(bins)
    count = groups.transform("size")
    offsets = groups.cumcount() - (count - 1) / 2
    return 0.7 * offsets / count


def plot_shap_summary(
    values: pd.DataFrame,
    *,
    top: int = 12,
    horizon: int | None = None,
) -> Any:
    """Plots signed contributions, colored by within-feature input percentile.

    Args:
        values: Complete output from historical_shap_values or shap_values.
        top: Number of features ranked by mean absolute contribution.
        horizon: Optional issue-relative lead to select.

    Returns:
        A Matplotlib figure. Each dot represents a forecast. Categorical
        labels are gray because their order has no numerical meaning.
    """
    limit = _validation.positive(top, "top")
    rows = contribution_plots._normalize(values)
    if "value" not in rows or rows["value"].isna().any():
        raise ValueError("Expected the input value for each feature")
    if horizon is not None:
        rows = rows[rows.horizon == _validation.positive(horizon, "horizon")]
    if rows.empty:
        raise ValueError("No forecasts match this horizon")
    effects, _ = contribution_plots._table(rows)
    names = effects.abs().mean().nlargest(limit).index
    figure = _figure(1)
    figure.set_size_inches(10, 1.75 + 0.5 * len(names))
    axis = figure.axes[0]
    colors = None
    for position, name in enumerate(names):
        subset = rows[rows.feature == name]
        x = subset.contribution.to_numpy()
        y = position + _offsets(x)
        if name.startswith("category_"):
            axis.scatter(x, y, color="gray", s=15, alpha=0.75)
            continue
        numeric = subset.value.astype(float)
        if not np.isfinite(numeric).all():
            raise ValueError("Expected finite numeric inputs")
        rank = (numeric.rank() - 0.5) / len(numeric)
        colors = axis.scatter(
            x, y, c=rank, cmap="coolwarm", vmin=0, vmax=1, s=15, alpha=0.75
        )
    if colors is not None:
        figure.colorbar(
            colors, ax=axis, label="Input percentile", ticks=[0, 0.5, 1]
        )
    axis.set_yticks(np.arange(len(names)), names, parse_math=False)
    axis.invert_yaxis()
    axis.axvline(0, color="0.5", lw=0.8)
    axis.set_xlabel("Contribution in target units")
    _title(axis, "Fitted forecast contributions")
    return figure
