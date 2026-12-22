# SPDX-License-Identifier: SUL-1.0
"""Align forecast draws, capacity decisions and released observations."""

from collections import abc

import numpy as np
import pandas as pd

from falak_ml.forecast import _validation
from falak_ml.forecast.components import Components
from falak_ml.forecast.distribution_plots import _threshold
from falak_ml.forecast.joint import _draws
from falak_ml.forecast.panel import _series_ids, _timestamps
from falak_ml.forecast.scoring import _values


def _sources(paths, actuals, as_of):
    """Keeps draw identity and never flattens competing forecasts together."""
    if isinstance(paths, Components):
        return paths, actuals
    grid, draws = _draws(paths)
    if len(draws) != 1 or grid.origin.nunique() != 1:
        raise ValueError("Select a single model and forecast origin")
    if as_of is not None and grid.origin.iloc[0] > as_of:
        raise ValueError("Forecast origin follows as_of")
    if "actual" in grid:
        if actuals is not None:
            raise ValueError("Sample paths already include actuals")
        actuals = grid.rename(columns={"actual": "y"})
    keys = ["unique_id", "ds", "sample", "prediction"]
    return Components.from_frame(paths[keys], value="prediction"), actuals


def _observations(actuals, index, as_of):
    """Allows sparse releases, with one observed value per date and series."""
    if actuals is None:
        return np.full(len(index), np.nan)
    if isinstance(actuals, Components):
        actuals = actuals.to_frame()
    if (
        not isinstance(actuals, pd.DataFrame)
        or not actuals.columns.is_unique
        or not {"unique_id", "ds", "y"}.issubset(actuals)
        or "sample" in actuals
    ):
        raise ValueError("Expected deterministic actuals with unique_id, ds, y")
    observed = pd.DataFrame(
        {
            "unique_id": _series_ids(actuals),
            "ds": _timestamps(actuals["ds"]),
            "actual": _values(actuals, "y"),
        }
    )
    if "available_at" in actuals:
        releases = _timestamps(actuals["available_at"])
        if (releases < observed["ds"]).any():
            raise ValueError("actual available_at precedes ds")
        if as_of is not None:
            observed.loc[releases >= as_of, "actual"] = np.nan
    elif as_of is not None:
        raise ValueError("Actuals need available_at when as_of is supplied")
    labels = observed.set_index(["unique_id", "ds"])["actual"]
    if labels.index.has_duplicates or not index.isin(labels.index).any():
        raise ValueError(
            "Expected unique actuals overlapping the selected paths"
        )
    return labels.reindex(index).to_numpy()


def _limits(labels, threshold):
    """Checks one capacity for each displayed component in display order."""
    if isinstance(threshold, abc.Mapping):
        if set(threshold) != set(labels) or None in threshold.values():
            raise ValueError("Provide one threshold per selected component")
        return np.array([_threshold(threshold[key]) for key in labels])
    return np.full(len(labels), _threshold(threshold))


def prepare(paths, actuals, components, level, threshold, as_of):
    """Computes marginal intervals and risks directly from aligned samples."""
    panel, actuals = _sources(paths, actuals, as_of)
    if components is not None:
        panel = panel.select(components=components)
    if isinstance(paths, Components) and as_of is not None:
        released = panel.available_at
        if released is None or (released >= as_of).any().any():
            raise ValueError(
                "All selected components need releases before as_of"
            )
    if panel.shape[2] < 2:
        raise ValueError("Expected at least two forecast draws")
    alpha = (1 - _validation.levels([level])[0]) / 2
    index = pd.MultiIndex.from_product(
        [panel.components, panel.dates], names=["unique_id", "ds"]
    )
    data = panel.to_array().transpose(1, 0, 2)
    data = data.reshape(len(index), -1)
    table = pd.DataFrame(index=index)
    try:
        with np.errstate(over="raise", invalid="raise"):
            table["lower"], table["median"], table["upper"] = np.quantile(
                data, [alpha, 0.5, 1 - alpha], axis=1
            )
            table["actual"] = _observations(actuals, index, as_of)
            table["error"] = table["median"] - table["actual"]
            if threshold is not None:
                limits = _limits(panel.components, threshold)
                table["threshold"] = limits.repeat(len(panel.dates))
                excess = data - table["threshold"].to_numpy()[:, None]
                table["exceedance"] = (excess > 0).mean(axis=1)
                table["expected_excess"] = np.maximum(excess, 0).mean(axis=1)
    except FloatingPointError as exc:
        raise ValueError("Rescale inputs to prevent numeric overflow") from exc
    inside = table["actual"].between(table["lower"], table["upper"])
    table["covered"] = inside.astype("boolean").where(table["actual"].notna())
    return table


def summarize(table):
    """Returns component scores using only observed dates in the denominator."""
    data = table.assign(
        absolute=table.error.abs(), width=table.upper - table.lower
    )
    return data.groupby(level="unique_id", sort=False).agg(
        observed=("actual", "count"),
        mae=("absolute", "mean"),
        bias=("error", "mean"),
        coverage=("covered", "mean"),
        mean_width=("width", "mean"),
    )
