# SPDX-License-Identifier: SUL-1.0
"""Interactive review of sample forecasts, observed errors and capacity risk."""

from collections import abc
from typing import Any

import numpy as np
import pandas as pd

from falak_ml.forecast import _diagnostic_inputs as inputs
from falak_ml.forecast import _explorer_data
from falak_ml.forecast._component_ops import _stamp
from falak_ml.forecast.components import Components
from falak_ml.forecast.diagnostic_plots import _ACCENT, _INK, _SERIES


def _plot(axis, name, data, level):
    """Plots bands and uses distinct symbols for observed interval misses."""
    dates = data.index
    axis.set_title(
        name, loc="left", color=_INK, weight="bold", parse_math=False
    )
    axis.grid(axis="y", color="#DCE4EA", linewidth=0.6)
    axis.spines[["right", "top", "left"]].set_visible(False)
    axis.spines["bottom"].set_color("#C4D1DB")
    axis.tick_params(colors=_INK, labelsize=9)
    axis.set_axisbelow(True)
    axis.fill_between(
        dates,
        data.lower,
        data.upper,
        color=_SERIES,
        alpha=0.16,
        label=f"{float(level):.1%} interval",
    )
    axis.vlines(dates, data.lower, data.upper, color=_SERIES, alpha=0.22)
    axis.plot(dates, data["median"], ".-", color=_SERIES, label="Median")
    if "threshold" in data:
        axis.axhline(data.threshold.iloc[0], ls="--", color=_INK, label="Limit")
    if data.actual.notna().any():
        axis.plot(
            dates,
            data.actual,
            marker="o",
            color=_INK,
            label="Observed",
            ms=4,
            lw=1,
            ls=":",
        )
        misses = data[data.covered.eq(False)]
        axis.scatter(
            misses.index,
            misses.actual,
            marker="x",
            color=_ACCENT,
            label="Outside interval",
            zorder=4,
            s=60,
        )
    if len(data) == 1:
        axis.set_xlim(
            dates[0] - pd.Timedelta(1, "D"), dates[0] + pd.Timedelta(1, "D")
        )
    return axis.axvline(dates[0], color=_ACCENT, lw=1.2)


def _readout(row):
    """Provides decision and error values for the current cursor date."""
    median = row["median"]
    text = f"Median {median:.4g}   [{row.lower:.4g}, {row.upper:.4g}]"
    if pd.notna(row.actual):
        text += f"    Observed {row.actual:.4g}    Error {row.error:+.4g}"
    if "threshold" in row:
        text += (
            f"\nAbove {row.threshold:.4g}   {row.exceedance:.1%}"
            f"    Mean excess {row.expected_excess:.4g}"
        )
    return text


class ForecastExplorer:
    """Linked date cursor and zoom controls created by explore_forecast().

    Keep the object alive while the chart is open. Hover to inspect a date.
    Scroll over a panel to zoom, press w to find the largest absolute error,
    and press r to restore the date range.
    """

    def __init__(self, table: pd.DataFrame, level: float):
        """Draws the validated display table and registers event handlers."""
        self._table = table
        self._groups = dict(list(table.groupby(level="unique_id", sort=False)))
        self._dates = table.index.get_level_values("ds").unique()
        self._x = inputs.backend("matplotlib.dates").date2num(self._dates)
        if (np.diff(self._x) <= 0).any():
            raise ValueError("Date spacing is below the chart's precision")
        plt = inputs.backend("matplotlib.pyplot")
        count = len(self._groups)
        self.figure: Any
        self.figure, axes = plt.subplots(
            count,
            1,
            sharex=True,
            squeeze=False,
            figsize=(10.5, 2.8 * count + 1.1),
            layout="constrained",
        )
        self._axes = axes[:, 0].tolist()
        self._cursors = []
        legend = {}
        for axis, (name, data) in zip(self._axes, self._groups.items()):
            self._cursors.append(_plot(axis, name, data.droplevel(0), level))
            handles, labels = axis.get_legend_handles_labels()
            legend.update(zip(labels, handles))
        self.figure.legend(
            legend.values(),
            legend.keys(),
            loc="outside lower center",
            ncols=len(legend),
            frameon=False,
            fontsize=9,
        )
        self._bounds = self._axes[0].get_xlim()
        self._position = None
        self._display(0)
        canvas = self.figure.canvas
        self._callbacks = [
            canvas.mpl_connect("motion_notify_event", self._move),
            canvas.mpl_connect("scroll_event", self._zoom),
            canvas.mpl_connect("key_press_event", self._key),
        ]

    @property
    def details(self) -> pd.DataFrame:
        """Returns decision and error metrics indexed by unique_id and ds."""
        return self._table.copy()

    @property
    def summary(self) -> pd.DataFrame:
        """Returns scores per component and mean width over forecast dates."""
        return _explorer_data.summarize(self._table)

    @property
    def selected(self) -> pd.Timestamp:
        """Returns the selected forecast date in UTC."""
        return self._dates[self._position]

    def _display(self, position):
        """Moves the shared cursor without recomputing sample statistics."""
        if self._position == position:
            return
        self._position = position
        self.figure.suptitle(
            str(self.selected), color=_INK, fontsize=12, weight="bold"
        )
        for axis, cursor, group in zip(
            self._axes, self._cursors, self._groups.values()
        ):
            cursor.set_xdata([self.selected, self.selected])
            axis.set_title(
                _readout(group.iloc[position]),
                loc="right",
                fontsize=9,
                color=_INK,
                linespacing=1.5,
            )
        self.figure.canvas.draw_idle()

    def select(self, date: Any) -> pd.DataFrame:
        """Selects an exact UTC date and returns one row per component."""
        stamp = _stamp(date)
        if stamp not in self._dates:
            raise ValueError("Select a forecast date")
        position = self._dates.get_loc(stamp)
        left, right = self._axes[0].get_xlim()
        if not left <= self._x[position] <= right:
            self._axes[0].set_xlim(self._bounds)
        self._display(position)
        return self._table.xs(stamp, level="ds").copy()

    def _move(self, event):
        if event.inaxes in self._axes and event.xdata is not None:
            self._display(int(np.argmin(np.abs(self._x - event.xdata))))

    def _zoom(self, event):
        if event.inaxes not in self._axes or event.xdata is None:
            return
        center = event.xdata
        start, stop = self._bounds
        left, right = event.inaxes.get_xlim()
        scale = 0.8 if event.step > 0 else 1.25
        lo = max(start, center + (left - center) * scale)
        hi = min(stop, center + (right - center) * scale)
        if hi - lo >= max((stop - start) / 1000, 1e-9):
            event.inaxes.set_xlim(lo, hi)
            self.figure.canvas.draw_idle()

    def _key(self, event):
        if event.key == "r":
            self._axes[0].set_xlim(self._bounds)
            self.figure.canvas.draw_idle()
        if event.key == "w" and self._table.error.notna().any():
            self.select(self._table.error.abs().idxmax()[1])

    def disconnect(self) -> None:
        """Removes the event handlers without closing the figure."""
        for ident in self._callbacks:
            self.figure.canvas.mpl_disconnect(ident)
        self._callbacks.clear()


def explore_forecast(
    paths: Components | pd.DataFrame,
    *,
    actuals: Components | pd.DataFrame | None = None,
    components: abc.Iterable[str] | None = None,
    level: float = 0.9,
    threshold: float | abc.Mapping[str, float] | None = None,
    as_of: Any = None,
) -> ForecastExplorer:
    """Builds linked interactive panels from one set of forecast draws.

    Args:
        paths: Sample rows for one model and origin, or a Components cube
            with at least two draws. Dataframe rows may include actuals.
        actuals: Optional deterministic Components or sparse unique_id, ds, y
            rows with optional available_at, when paths omit actuals.
        components: Ordered subset of series names to display.
        level: Central empirical interval mass between zero and one.
        threshold: Common limit or a mapping for every displayed component.
            Risk uses strict exceedances. Mean excess includes zero outcomes.
        as_of: Optional UTC review time. Actuals require available_at and only
            earlier reports enter scores or plots. Path origins cannot lie in
            the future. Raw Components require explicit earlier releases.

    Returns:
        Explorer with a Matplotlib figure, interactive controls and tables.
        Error is forecast median minus observed value.
    """
    cutoff = None if as_of is None else _stamp(as_of)
    table = _explorer_data.prepare(
        paths, actuals, components, level, threshold, cutoff
    )
    return ForecastExplorer(table, level)
