# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Darts 0.48.1, Copyright 2019 Unit8 SA.
# darts/dataprocessing/dtw/_plot.py (plot_alignment)
# Changes: positional axes, bounded connector count, no global plot state
# and a companion view of the entire alignment path.
"""Inspect matched values and timing shifts in a dynamic time warp."""

from typing import Any

import numpy as np

from falak_ml.forecast import _diagnostic_inputs as inputs
from falak_ml.forecast import _validation
from falak_ml.forecast.diagnostic_plots import _ACCENT, _INK, _SERIES
from falak_ml.forecast.dtw import Alignment


def _trace(values, component):
    matrix = values.reshape(len(values), -1)
    if (
        not isinstance(component, (int, np.integer))
        or isinstance(component, (bool, np.timedelta64))
        or not 0 <= component < matrix.shape[1]
    ):
        raise ValueError("component must be a zero-based component index")
    return matrix[:, component]


def plot_alignment(
    alignment: Alignment, *, component: int = 0, max_links: int = 60
) -> Any:
    """Plots two series, their matched rows and the full positional path.

    Args:
        alignment: Result of dtw or fast_dtw.
        component: Zero-based component displayed from both series.
        max_links: Maximum number of connectors in the overlay. At least two
            are needed to include both endpoints of a nontrivial path.

    Returns:
        A Matplotlib figure with the overlay and the complete warp path.
    """
    if not isinstance(alignment, Alignment):
        raise ValueError("Expected an Alignment from dtw or fast_dtw")
    limit = _validation.positive(max_links, "max_links")
    if limit < 2:
        raise ValueError("max_links must be at least two")
    left, right = (_trace(v, component) for v in alignment.warped())
    i, j = alignment.path.T
    n = min(limit, len(i))
    rows = np.linspace(0, len(i) - 1, num=n, dtype=int)
    x_coords, y_coords = np.full((2, n * 3), np.nan)
    x_coords[0::3], x_coords[1::3] = i[rows], j[rows]
    y_coords[0::3], y_coords[1::3] = left[rows], right[rows]

    figures = inputs.backend("matplotlib.figure")
    figure = figures.Figure(constrained_layout=True, figsize=(10, 4))
    overlay, path = figure.subplots(1, 2, width_ratios=[1.7, 1])
    overlay.plot(x_coords, y_coords, color="#A5ADB7", linewidth=0.85)
    for x, y, name, color in (
        (i, left, "Left", _SERIES),
        (j, right, "Right", _ACCENT),
    ):
        keep = np.diff(x, prepend=-1) > 0
        marker = "o" if x[-1] < 30 else None
        overlay.plot(x[keep], y[keep], label=name, color=color, marker=marker)
    overlay.set(
        title=f"Matched observations · {n} of {len(i)} links",
        xlabel="Row position",
        ylabel=f"Value of component {component}",
    )
    overlay.legend()
    path.plot([0, i[-1]], [0, j[-1]], "--", color="#A5ADB7")
    path.plot(i, j, color=_INK, marker="." if len(i) < 30 else None)
    path.set(
        title=f"Path cost {alignment.distance:.5g}",
        xlabel="Left row",
        ylabel="Right row",
    )
    return figure
