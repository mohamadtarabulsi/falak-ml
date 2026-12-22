# SPDX-License-Identifier: SUL-1.0
"""Plot one forecast vintage per series using Falak's native tables."""

from collections import abc
import datetime
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _diagnostic_inputs as inputs
from falak_ml.forecast import _validation
from falak_ml.forecast import scoring
from falak_ml.forecast.data import DataSource, read_data
from falak_ml.forecast.diagnostic_plots import (
    _ACCENT,
    _INK,
    _SERIES,
    _figure,
    _title,
)
from falak_ml.forecast.distribution import _matrix
from falak_ml.forecast.panel import (
    Panel,
    _normalize,
    _series_ids,
    _timestamps,
)
from falak_ml.forecast.scoring import _values


def _observations(source: DataSource | Panel) -> pd.DataFrame:
    """Keeps labels keyed by series and date, independent of row order."""
    data = source.all_rows if isinstance(source, Panel) else read_data(source)
    data = data.reset_index(drop=True)
    rows = _normalize(data, ())
    if rows.duplicated(["unique_id", "ds"]).any():
        raise ValueError("Duplicate observations at the same date")
    if "available_at" in data:
        observed = rows["y"].notna()
        releases = _timestamps(data.loc[observed, "available_at"])
        if (releases < rows.loc[observed, "ds"]).any():
            raise ValueError("available_at precedes ds")
        rows["available_at"] = releases
    else:
        rows["available_at"] = rows["ds"]
    return rows.sort_values("ds").set_index(["unique_id", "ds"])


def _select(
    predictions: pd.DataFrame,
    model: str | None,
    origin: str | datetime.datetime | None,
    ids: abc.Sequence[str | int] | None,
) -> list[pd.DataFrame]:
    """Selects a single origin independently for each requested series."""
    if (
        not isinstance(predictions, pd.DataFrame)
        or not predictions.columns.is_unique
        or predictions.empty
        or not {"model", "origin", "ds", "unique_id"}.issubset(predictions)
    ):
        raise ValueError("Expected a nonempty forecast table")
    rows = predictions.reset_index(drop=True)
    rows["unique_id"] = _series_ids(rows)
    for name in ("origin", "ds"):
        rows[name] = _timestamps(rows[name])
    if model is None:
        if rows["model"].nunique(dropna=False) != 1:
            raise ValueError("Choose a model with model= for multiple models")
    else:
        rows = rows.loc[rows["model"] == model]
    if origin is not None:
        stamp = _timestamps(pd.Series([origin], name="origin")).iloc[0]
        rows = rows.loc[rows["origin"] == stamp]
    if rows.empty:
        raise ValueError("No forecasts for that model and origin")
    if isinstance(ids, (str, bytes)):
        raise ValueError("Provide ids as a sequence of series labels")
    groups = rows.groupby("unique_id", sort=False)
    names = list(groups.groups) if ids is None else [str(key) for key in ids]
    if not names or len(names) != len(set(names)):
        raise ValueError("Expected a nonempty list of distinct ids")
    selected = []
    for name in names:
        if name not in groups.groups:
            raise ValueError(f"No forecasts for unique_id {name!r}")
        group = groups.get_group(name)
        selected.append(group.loc[group.origin == group.origin.max()])
    return selected


def _history(
    observations: pd.DataFrame,
    dates: pd.DataFrame,
    limit: int | None,
) -> pd.Series:
    """Excludes unreleased labels even when plotting a completed backtest."""
    key, origin = dates["unique_id"].iloc[0], dates["origin"].iloc[0]
    if key not in observations.index.get_level_values("unique_id"):
        raise ValueError(f"Missing history for unique_id {key!r}")
    data = observations.loc[key]
    visible = (data.index < origin) & (data["available_at"] < origin)
    if "train_end" in dates:
        end = _timestamps(dates["train_end"])
        if end.nunique() != 1 or end.iloc[0] >= origin:
            raise ValueError("Expected one train_end before the origin")
        visible &= data.index <= end.iloc[0]
    # Mask gaps within the visible window so the line breaks at missing dates.
    values = data["y"].where(visible)
    known = values.dropna()
    if known.empty:
        raise ValueError(f"No released history before origin for {key!r}")
    start = known.index[0 if limit is None else -min(limit, len(known))]
    return values.loc[start : known.index[-1]]


def _held_out(dates: pd.DataFrame, actuals: pd.DataFrame | None) -> np.ndarray:
    """Aligns optional labels by key and rejects contradictory outcomes."""
    values = np.full(len(dates), np.nan)
    if "actual" in dates:
        available = dates["actual"].notna()
        values[available] = _values(dates.loc[available], "actual")
    if actuals is not None:
        keys = pd.MultiIndex.from_frame(dates[["unique_id", "ds"]])
        extra = actuals["y"].reindex(keys).to_numpy(dtype=float)
        overlap = np.isfinite(extra) & np.isfinite(values)
        if not np.array_equal(extra[overlap], values[overlap]):
            raise ValueError("Held-out values disagree with forecast actuals")
        values = np.where(np.isfinite(extra), extra, values)
    return values


def _band(
    axis: Any,
    x: pd.Series,
    lower: np.ndarray,
    upper: np.ndarray,
    label: str,
) -> None:
    """Keeps isolated bounds visible, including single-step horizons."""
    valid = np.isfinite(lower)
    if not valid.any():
        return
    axis.fill_between(x, lower, upper, color=_SERIES, alpha=0.18, label=label)
    isolated = valid & ~np.r_[False, valid[:-1]] & ~np.r_[valid[1:], False]
    if isolated.any():
        axis.vlines(
            x[isolated],
            lower[isolated],
            upper[isolated],
            color=_SERIES,
            alpha=0.55,
            linewidth=4,
        )


def _forecast(axis: Any, rows: pd.DataFrame) -> pd.DataFrame:
    """Draws reported estimates without inventing a missing point estimate."""
    if {"quantile", "sample"}.intersection(rows):
        dates, levels, values = _matrix(rows, history=False)
        if "sample" in rows:
            levels = np.array([0.1, 0.5, 0.9])
            values = np.quantile(values, levels, axis=1).T
        label = f"Q{levels[0]:g} – Q{levels[-1]:g}"
        if len(levels) > 1:
            _band(axis, dates["ds"], values[:, 0], values[:, -1], label)
        if 0.5 in levels:
            lines = [("Median", values[:, levels == 0.5].ravel())]
        else:
            lines = [
                (f"Q{levels[i]:g}", values[:, i])
                for i in (0, -1)
                if i == 0 or len(levels) > 1
            ]
    else:
        scoring.check_times(rows, history=False)
        dates = rows.sort_values("horizon")
        _band(axis, dates["ds"], *scoring.bounds(dates), "Interval")
        lines = [("Forecast", _values(dates, "prediction"))]
    if (
        dates["ds"].duplicated().any()
        or not dates["ds"].is_monotonic_increasing
    ):
        raise ValueError("Forecast dates must increase with horizon")
    for index, (name, y) in enumerate(lines):
        axis.plot(
            dates["ds"],
            y,
            label=name,
            color=_SERIES,
            marker="o",
            markersize=4,
            linestyle="--" if index else "-",
            linewidth=1.8,
        )
    return dates


def _draw(
    axis: Any,
    rows: pd.DataFrame,
    observations: pd.DataFrame,
    actuals: pd.DataFrame | None,
    limit: int | None,
    show_actuals: bool,
) -> None:
    """Draws one origin and its observations, predictions and outcomes."""
    dates = _forecast(axis, rows)
    history = _history(observations, dates, limit)
    axis.plot(
        history.index,
        history,
        color=_INK,
        label="Observed",
        linewidth=1.5,
        marker="." if len(history) < 12 else None,
    )
    cutoff = dates["origin"].iloc[0]
    axis.axvline(
        cutoff,
        label="Origin",
        linestyle="--",
        linewidth=1,
        color="#688396",
        zorder=1,
    )
    if show_actuals:
        actual = _held_out(dates, actuals)
        if np.isfinite(actual).any():
            axis.plot(
                dates["ds"],
                actual,
                label="Held out",
                color=_ACCENT,
                marker="x",
                linestyle=":",
                markersize=6,
                linewidth=1.4,
            )
    series = dates["unique_id"].iloc[0]
    model = dates["model"].iloc[0]
    title = f"{series}   /   {model}"
    _title(axis, title)
    axis.set_title(f"{cutoff} UTC", loc="right", fontsize=9, color=_INK)
    formatter = inputs.backend("matplotlib.dates").ConciseDateFormatter
    axis.xaxis.set_major_formatter(formatter(axis.xaxis.get_major_locator()))
    axis.margins(x=0.025, y=0.12)
    axis.legend(
        frameon=False,
        fontsize=8,
        loc="upper left",
        ncol=5,
        bbox_to_anchor=(0, -0.15),
        borderaxespad=0,
    )


def plot_forecast(
    history: DataSource | Panel,
    predictions: pd.DataFrame,
    *,
    actuals: DataSource | Panel | None = None,
    model: str | None = None,
    origin: str | datetime.datetime | None = None,
    ids: abc.Sequence[str | int] | None = None,
    max_history: int | None = 60,
    show_actuals: bool = True,
) -> Any:
    """Plots predictions and released history for a single model.

    Args:
        history: Panel or observations with ds, y and optional unique_id and
            available_at. Only rows released before the origin are shown.
        predictions: Predictor or backtest table. Point forecasts may include
            lower and upper. Long quantile or sample tables are also accepted.
        actuals: Optional separate observations to align by series and date.
            Matching embedded actuals must agree.
        model: Required if the table contains multiple models.
        origin: UTC forecast origin. Defaults to the latest for each series.
        ids: Series to plot in order. Defaults to all selected series.
        max_history: Maximum observed points per series, or None for all.
        show_actuals: Show embedded or separately supplied held-out labels.

    Returns:
        A Matplotlib figure with one axis per series. No display is opened.
    """
    if max_history is not None:
        max_history = _validation.positive(max_history, "max_history")
    if not isinstance(show_actuals, bool):
        raise ValueError("show_actuals must be a boolean")
    rows = _select(predictions, model, origin, ids)
    observations = _observations(history)
    held = (
        _observations(actuals) if actuals is not None and show_actuals else None
    )
    figure = _figure(len(rows))
    figure.set_size_inches(9, 3.3 * len(rows))
    for axis, group in zip(figure.axes, rows):
        _draw(axis, group, observations, held, max_history, show_actuals)
    return figure
