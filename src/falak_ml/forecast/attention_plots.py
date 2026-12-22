# SPDX-License-Identifier: SUL-1.0 AND Apache-2.0
# Adapted from Darts 0.48.1, Copyright 2019 Unit8 SA.
# darts/explainability/tft_explainer.py (TFTExplainer.plot_attention and
# TFTExplainer._plot_cov_selection). Changes: validate recorded tensors,
# select by series and block, retain patch ranges and group small weights.
"""Visualize learned attention and channel weights in neural reports."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _validation
from falak_ml.forecast.diagnostic_plots import _figure, _title, _SERIES

if TYPE_CHECKING:
    from falak_ml.forecast._neural_reports import NeuralReport


def _weights(rows: pd.DataFrame, query: list, key: list) -> pd.DataFrame:
    """Checks that a full probability vector exists at every query."""
    if rows.duplicated(query + key).any():
        raise ValueError("Duplicate weights for one query and key")
    table = rows.pivot(index=query, columns=key, values="weight").astype(float)
    values = table.to_numpy()
    if (
        not np.isfinite(values).all()
        or (values < 0).any()
        or not np.allclose(values.sum(axis=1), 1.0, atol=1e-6)
    ):
        raise ValueError("Expected complete nonnegative weights summing to one")
    return table.sort_index().sort_index(axis=1)


def _labels(index: pd.Index) -> list[str]:
    """Displays dates or inclusive intervals, retaining subdaily precision."""
    if isinstance(index, pd.MultiIndex):
        return [
            f"{a} – {b}"
            for a, b in zip(
                _labels(index.get_level_values(0)),
                _labels(index.get_level_values(1)),
            )
        ]
    return [str(value).removesuffix(" 00:00:00") for value in index]


def _ticks(index: pd.Index, count: int) -> tuple[np.ndarray, list[str]]:
    positions = np.unique(np.linspace(0, len(index) - 1, count, dtype=int))
    return positions, _labels(index[positions])


def _attention(fig, ax, rows: pd.DataFrame, title: str):
    """Draws one normalized heat map with exact query and key positions."""
    patch = "channel" in rows
    query = ["query_start", "query_ds"] if patch else ["query_ds"]
    key = ["key_start", "key_ds"] if patch else ["key_ds"]
    matrix = _weights(rows, query, key)
    x, y = np.meshgrid(
        np.arange(len(matrix.columns) + 1) - 0.5,
        np.arange(len(matrix) + 1) - 0.5,
    )
    colors = ax.pcolormesh(
        x, y, matrix.values, cmap="viridis", shading="flat", vmin=0, vmax=1
    )
    ax.set_xlim(-0.5, len(matrix.columns) - 0.5)
    ax.set_ylim(len(matrix) - 0.5, -0.5)
    ax.set_xticks(*_ticks(matrix.columns, 8), rotation=30, ha="right")
    ax.set_yticks(*_ticks(matrix.index, 8))
    ax.set_xlabel("Key patch" if patch else "Key date")
    ax.set_ylabel("Query patch" if patch else "Query date")
    ax.grid(False)
    if not patch:
        position = matrix.columns.searchsorted(rows.block_start.iloc[0])
        if 0 < position < len(matrix.columns):
            ax.axvline(position - 0.5, color="white", ls="dashed", lw=1.6)
    fig.colorbar(colors, ax=ax, orientation="vertical", label="Attention")
    _title(ax, title)


def _selection(ax, rows: pd.DataFrame, stage: str, top: int) -> int:
    """Summarizes all positions in one stage without renormalizing the top k."""
    table = _weights(rows, ["ds"], ["feature"])
    weights = table.mean().sort_values(ascending=False, kind="stable")
    importance = (100 * weights.iloc[:top]).to_frame().T
    if len(weights) > top:
        importance[f"Other inputs ({len(weights) - top})"] = (
            100 * weights.iloc[top:].sum()
        )
    importance = importance.iloc[:, ::-1]
    ax.barh(
        importance.columns.tolist(),
        importance.values[0].tolist(),
        color=_SERIES,
    )
    _title(ax, f"{stage.title()} selection over {len(table)} positions")
    ax.set_ylabel("Variable", fontsize=12)
    ax.set_xlabel("Mean selection weight (%)")
    ax.set_xlim(0, 100)
    return len(importance.columns)


def plot_attention(
    report: NeuralReport,
    *,
    unique_id: str | None = None,
    block_start: Any = None,
    condition: float | None = None,
    channel: str | None = None,
    top: int = 12,
) -> Any:
    """Shows one model invocation and its selection weights, where available.

    Args:
        report: Output of FittedNeural.report.
        unique_id: Required for reports containing multiple series.
        block_start: First prediction in a selected block, in UTC. Required
            for forecasts spanning more than one block.
        condition: Probability level for quantile-conditioned models.
        channel: Input channel for patch attention, e.g. "y".
        top: Number of named channels in each selection plot.

    Returns:
        A Matplotlib figure with attention and any variable selection panels.
    """
    top = _validation.positive(top, "top")
    rows, selection = report.attention, report.selection
    if block_start is not None:
        block_start = pd.to_datetime(block_start, utc=True).tz_localize(None)
    labels = []
    for field, value in (
        ("unique_id", unique_id),
        ("origin", None),
        ("block_start", block_start),
        ("condition", condition),
        ("channel", channel),
    ):
        if field not in rows and value is None:
            continue
        if value is not None:
            if field not in rows:
                raise ValueError(f"This report has no {field}")
            rows = rows[rows[field] == value]
        if rows.empty:
            raise ValueError(f"No attention matches the selected {field}")
        if rows[field].nunique() != 1:
            raise ValueError(f"Select one {field} to plot attention")
        item = rows[field].iloc[0]
        if not selection.empty:
            selection = selection[selection[field] == item]
        labels.append(f"{field} {item}")
    stages = list(selection.groupby("stage")) if not selection.empty else []
    figure = _figure(len(stages) + 1)
    axes = list(figure.axes)
    _attention(figure, axes[0], rows, "  ·  ".join(labels))
    heights = [4.6]
    for axis, (stage, group) in zip(axes[1:], stages):
        count = _selection(axis, group, stage, top)
        heights.append(max(2.0, 1.2 + 0.35 * count))
    axes[0].get_gridspec().set_height_ratios(heights)
    figure.set_size_inches(12.5, sum(heights))
    return figure
