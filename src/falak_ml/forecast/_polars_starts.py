# SPDX-License-Identifier: SUL-1.0
"""Leaves series that start late out of the first windows of a backtest."""

from __future__ import annotations

from collections import abc
import dataclasses
from typing import Any, TYPE_CHECKING
import warnings

from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl

    from falak_ml.forecast import _polars_categories
    from falak_ml.forecast import polars_alignment
    from falak_ml.forecast import polars_design
    from falak_ml.forecast import polars_fitted
    from falak_ml.forecast import polars_input
    from falak_ml.forecast import polars_targets

_SHOWN = 5


def late(panel: polars_input.Panel) -> list[str | int]:
    """Names the series that start after the first date of the table."""
    engine = _library("polars")
    first = panel.frame.group_by("unique_id").agg(engine.col("step").min())
    return first.filter(first["step"] > 0)["unique_id"].sort().to_list()


def enough(
    targets: polars_targets.Targets,
    history: pl.DataFrame,
    stats: pl.DataFrame | None,
) -> pl.DataFrame:
    """Drops the series that are too short for the target transforms."""
    engine = _library("polars")
    if stats is not None:
        history = history.join(stats, on="unique_id", how="semi")
    used = sum(targets.differences)
    if not used:
        return history
    rows = engine.col("y").count().over("unique_id")
    return history.filter(rows > used + 1)


def ready(
    design: polars_design.Design,
    origin: int,
    features: polars_alignment.FeatureTable,
) -> polars_design.Design:
    """Keeps the series with every input that a forecast at origin needs.

    Series that start with the table always stay, because a gap in their
    inputs is a mistake in the data or the options.
    """
    names = late(design.panel)
    complete = features.at(origin).drop_nulls()
    short = set(names).difference(complete["unique_id"].to_list())
    if not short:
        return design

    def kept(frame):
        return frame.filter(~frame["unique_id"].is_in(list(short)))

    panel = dataclasses.replace(design.panel, frame=kept(design.panel.frame))
    if panel.frame.is_empty():
        return design
    held = design.features
    return dataclasses.replace(
        design,
        panel=panel,
        features=None if held is None else held.without(short),
    )


def shared(tables: abc.Sequence[pl.DataFrame]) -> list[pl.DataFrame]:
    """Keeps the validation rows that every candidate forecasts.

    Candidates with long lags leave a late series out of more windows. All
    of them must be scored on the same rows.
    """
    keys = ["origin", "unique_id", "ds"]
    last = tables[-1]
    if len(tables) > 1:
        last = last.join(tables[0], on=keys, how="semi", maintain_order="left")
    rows = [
        (
            frame
            if frame.height == last.height
            else frame.join(last, on=keys, how="semi", maintain_order="left")
        )
        for frame in (*tables[:-1], last)
    ]
    first = rows[0].drop("model", "prediction")
    if last.is_empty() or not first.equals(last.drop("model", "prediction")):
        raise ValueError("Candidates must forecast the same validation rows")
    return rows


def _listed(names: abc.Sequence[str]) -> str:
    """Joins the first names and counts the others."""
    more = len(names) - _SHOWN
    parts = [*names[:_SHOWN], *([f"{more} more series"] if more > 0 else [])]
    return ", ".join(parts)


def announce(names: abc.Sequence, fitted: polars_fitted.PolarsFitted) -> None:
    """Warns which series the deployed model has no forecast for."""
    # pylint: disable-next=protected-access
    kept = set(fitted._state.features["unique_id"].to_list())
    lost = [str(name) for name in names if name not in kept]
    if lost:
        warnings.warn(
            "No forecast for series with too little history for the lags: "
            f"{_listed(lost)}. Shorter lags need less",
            UserWarning,
            stacklevel=4,
        )


def deploy(
    design: polars_design.Design | _polars_categories.Folds,
    short: str = "skip",
    **options: Any,
) -> polars_fitted.PolarsFitted:
    """Fits on all rows, with or without the series that are too short."""
    if short not in ("raise", "skip"):
        raise ValueError(f"short must be 'raise' or 'skip', not {short!r}")
    names = late(design.panel) if short == "skip" else []
    fitted = design.fit(design.panel.count, partial=bool(names), **options)
    announce(names, fitted)
    return fitted


def report(names: abc.Sequence, windows: abc.Sequence[pl.DataFrame]) -> None:
    """Warns which series some windows have no forecast for."""
    lost = []
    for name in names:
        count = sum(not (rows["unique_id"] == name).any() for rows in windows)
        if count:
            lost.append(f"{name} ({count} of {len(windows)} windows)")
    if not lost:
        return
    warnings.warn(
        "Series that start late are left out of the windows before they have "
        f"enough history: {_listed(lost)}. Use fewer windows or shorter "
        "lags to test them more often",
        UserWarning,
        stacklevel=4,
    )
