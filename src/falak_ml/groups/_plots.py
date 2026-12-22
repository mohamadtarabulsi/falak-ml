# SPDX-License-Identifier: SUL-1.0
"""Draws the map of all items, colored by group."""

from typing import Any

import pandas as pd

from falak_ml.forecast import _diagnostic_inputs

_MOST_POINTS = 5000


def draw(places: pd.DataFrame, title: str) -> Any:
    """Returns a Matplotlib figure with one dot per item.

    Args:
        places: Columns x, y and group.
        title: Text above the map.
    """
    if len(places) > _MOST_POINTS:
        places = places.sample(_MOST_POINTS, random_state=0)
    figures = _diagnostic_inputs.backend("matplotlib.figure")
    figure = figures.Figure(figsize=(7, 5), layout="constrained")
    axes = figure.subplots()
    for group, rows in places.groupby("group"):
        axes.scatter(rows["x"], rows["y"], s=12, label=f"Group {group}")
    axes.set(title=title, xlabel="Main difference", ylabel="Second difference")
    axes.legend(frameon=False)
    return figure
