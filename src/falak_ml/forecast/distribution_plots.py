# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Darts 0.48.1, Copyright 2019 Unit8 SA.
# darts/utils/statistics.py (plot_hist). Changes: slice named axes before
# flattening, check publication times and report empirical exceedance rates.
"""Inspect marginal distributions of observations or forecast paths."""

import math
import numbers
from collections import abc
from typing import Any

import numpy as np

from falak_ml.forecast import _diagnostic_inputs as inputs
from falak_ml.forecast import _validation
from falak_ml.forecast._component_ops import _stamp
from falak_ml.forecast.components import Components
from falak_ml.forecast.diagnostic_plots import _ACCENT, _INK, _SERIES


def _published(data, date, components, as_of):
    """Keeps complete dates across the selected components."""
    if not isinstance(data, Components):
        raise TypeError("Expected Components")
    subset = data.select(start=date, end=date, components=components)
    dates = subset.dates
    values = subset.to_array()
    if as_of is not None:
        releases = subset.available_at
        if releases is None:
            raise ValueError("as_of requires explicit available_at")
        keep = releases.lt(_stamp(as_of)).all(axis=1)
        if not keep.any():
            raise ValueError("No complete dates published before as_of")
        values = values[keep.to_numpy()]
        dates = dates[keep]
    return dates, subset.components, values


def _threshold(value):
    if value is None:
        return None
    if (
        isinstance(value, (bool, np.timedelta64))
        or not isinstance(value, numbers.Real)
        or not math.isfinite(value)
    ):
        raise ValueError("threshold must be a finite number")
    return float(value)


def plot_distribution(
    data: Components,
    *,
    date: Any = None,
    components: abc.Iterable[str] | None = None,
    as_of: Any = None,
    bins: int = 20,
    density: bool = False,
    threshold: float | None = None,
) -> Any:
    """Draws one histogram per component with optional exceedance rates.

    Args:
        data: Observations or sampled forecasts, optionally preselected.
        date: One exact timestamp in UTC. Omit to pool all selected dates.
        components: Named subset in display order. Defaults to all.
        as_of: Only pool dates with all selected components released
            strictly before this cutoff. Requires explicit release times.
        bins: Number of equal-width bins per component.
        density: Normalize each histogram to unit area.
        threshold: Display the fraction of entries above this value.

    Returns:
        A Matplotlib figure. Each time and sample pair has equal weight.
        Pooling over time describes marginal levels, not path totals.
    """
    bins = _validation.positive(bins, "bins")
    if bins > 1000:
        raise ValueError("Select at most 1000 bins")
    if not isinstance(density, bool):
        raise TypeError("density must be boolean")
    threshold = _threshold(threshold)
    dates, labels, values = _published(data, date, components, as_of)
    n_components = len(labels)
    n_cols = 1 if n_components == 1 else 2
    n_rows = math.ceil(n_components / n_cols)

    figures = inputs.backend("matplotlib.figure")
    fig = figures.Figure(
        constrained_layout=True, figsize=(5 * n_cols, 3 * n_rows + 0.4)
    )
    gs = fig.add_gridspec(n_rows, n_cols)
    window = str(dates[0])
    if len(dates) > 1:
        window += f" to {dates[-1]}  ·  {len(dates)} dates"
    fig.suptitle(f"{window} UTC  ·  {values.shape[2]} samples per date")
    ax_all = [fig.add_subplot(gs[i]) for i in range(n_components)]
    for i, (label, axis) in enumerate(zip(labels, ax_all)):
        entries = values[:, i, :].ravel()
        axis.hist(
            entries,
            bins=bins,
            density=density,
            color=_SERIES,
            edgecolor="white",
        )
        axis.set_xlabel("Value")
        axis.set_ylabel("Count" if not density else "Probability density")
        if threshold is not None:
            above = (entries > threshold).mean()
            label += f"  ·  {above:.1%} above {threshold:g}"
            if entries.min() <= threshold <= entries.max():
                axis.axvline(threshold, color=_ACCENT, linestyle="--")
        axis.set_title(
            label,
            loc="left",
            color=_INK,
            fontsize=11,
            weight="bold",
            parse_math=False,
        )
    return fig
