# SPDX-License-Identifier: SUL-1.0
"""Linear alignment on a sorted panel with contiguous, staggered series."""

from __future__ import annotations

from collections import abc
from typing import TYPE_CHECKING

import numpy as np

from falak_ml.forecast import _polars_errors
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl

_KEYS = ["unique_id", "ds"]


def _flagged(frame: pl.DataFrame) -> pl.DataFrame:
    """Tell Polars that the IDs are sorted, so nothing checks them again."""
    return frame.with_columns(frame["unique_id"].set_sorted())


def ordered(frame: pl.DataFrame) -> pl.DataFrame:
    """Order contiguous blocks by the normalized string ID when possible."""
    ids = frame["unique_id"]
    dates = frame["ds"]
    starts = ids.ne_missing(ids.shift(1))
    if (~starts & (dates < dates.shift(1))).any():
        return _flagged(frame.sort("unique_id", "ds"))
    positions = starts.arg_true()
    keys = ids.gather(positions)
    if keys.is_sorted():
        return _flagged(frame)
    # A panel in ascending integer order need not be in ascending string
    # order. Sort its runs by ID, falling back for interleaved series.
    if keys.n_unique() != len(keys):
        return _flagged(frame.sort("unique_id", "ds"))
    order = keys.arg_sort().to_numpy()
    source = positions.to_numpy().astype(np.int64)
    lengths = np.diff(source, append=frame.height)[order]
    destination = lengths.cumsum() - lengths
    offsets = np.repeat(source[order] - destination, lengths)
    offsets += np.arange(frame.height)
    return _flagged(frame[offsets])


def common_end(
    ids: pl.Series, steps: pl.Series, observed: pl.Series, size: int
) -> int:
    """Validate every within-series transition and the label cutoff."""
    end = (ids != ids.shift(-1)).fill_null(True)
    # The caller sorts IDs and dates. A step of exactly one within each
    # series rejects both duplicates and gaps, even if their counts cancel.
    if (
        not ids.is_sorted()
        or (end & (steps != size - 1)).any()
        or (~end & (steps.shift(-1) != steps + 1)).any()
    ):
        raise ValueError("Need one row per series and timestamp after start")
    last = steps.filter(observed).max()
    if (
        last is None
        or (end.shift(1, fill_value=True) & (steps > last)).any()
        or not observed.equals(steps <= last)
    ):
        raise ValueError("Need complete history of y through a common end")
    return last + 1


def with_slot(
    history: pl.DataFrame, origin: int, instant: pl.Expr
) -> pl.DataFrame:
    """Insert one prediction slot per series without re-sorting the panel."""
    engine = _library("polars")
    ids = history["unique_id"]
    steps = history["step"]
    if (
        not ids.is_sorted()
        or ((ids == ids.shift(1)) & (steps < steps.shift(1))).any()
    ):
        # Recursive inference appends feedback across IDs at each step.
        history = history.sort("unique_id", "step")
        ids = history["unique_id"]
    ends = (ids != ids.shift(-1)).fill_null(True).arg_true().to_numpy()
    slot = engine.DataFrame({"unique_id": ids.gather(ends)}).with_columns(
        ds=instant, step=engine.lit(origin, engine.Int64)
    )
    combined = engine.concat([history, slot], how="diagonal")
    is_slot = np.zeros(combined.height, dtype=bool)
    is_slot[ends + np.arange(1, len(ends) + 1)] = True
    order = np.empty(combined.height, dtype=ends.dtype)
    order[~is_slot] = np.arange(history.height, dtype=ends.dtype)
    order[is_slot] = np.arange(
        history.height, combined.height, dtype=ends.dtype
    )
    return combined[order]


def _narrow(mask: pl.Series, keep: pl.Series) -> pl.Series:
    """Keep only some of the rows that a mask selects."""
    chosen = mask.to_numpy(writable=True)
    chosen[chosen] = keep.to_numpy()
    return _library("polars").Series(chosen)


def training(
    features: pl.DataFrame,
    frame: pl.DataFrame,
    selected: list[str],
    origin: int,
    lead: int,
    max_history: int | None,
    names: abc.Sequence[str] = (),
) -> pl.DataFrame:
    """Pair issued rows to their targets and check the full key alignment.

    Rows need a released target and a value for each name in the features.
    """
    engine = _library("polars")
    start = 0 if max_history is None else max(0, origin - max_history)
    step = engine.col("step")
    delta = lead - 1
    origins = features.select(
        (step >= start) & (step < origin - delta)
    ).to_series()
    due = (step >= start + delta) & (step < origin)
    if delta:
        # Drop each series' first delta targets. Steps are consecutive and
        # all series share their last step, so a row that is delta steps
        # older belongs to the same series.
        due &= step - step.shift(delta) == delta
    due = frame.select(due.fill_null(False)).to_series()
    ready = frame.select(
        (engine.col("release") <= origin) & engine.col("y").is_not_null()
    )
    keep = ready.to_series().filter(due)
    if len(keep) == origins.sum():
        required = [name for name in names if name in features.columns]
        if required:
            known = features.select(
                engine.all_horizontal(engine.col(*required).is_not_null())
            )
            keep &= known.to_series().filter(origins)
        # Copy the wide tables once, after all conditions are known.
        rows = features.filter(_narrow(origins, keep))
        target = frame.select("unique_id", "step", *selected).filter(
            _narrow(due, keep)
        )
        if rows["unique_id"].equals(target["unique_id"]) and (
            rows["step"] + delta
        ).equals(target["step"]):
            return rows.hstack(target.select(selected))
    raise ValueError("Training features and targets are misaligned")


def on_grid(values: pl.DataFrame, grid: pl.DataFrame) -> pl.DataFrame:
    """Returns one planned row per forecast date, in the order of the grid.

    Rows after the last forecast date of their series are left out.
    """
    engine = _library("polars")
    rows = values
    if values.height > grid.height:
        ends = grid.group_by("unique_id").agg(end=engine.col("ds").max())
        dates = values.select(_KEYS).join(
            ends, on="unique_id", how="left", maintain_order="left"
        )
        rows = values.filter((dates["ds"] <= dates["end"]).fill_null(True))
    if not rows.select(_KEYS).equals(grid.select(_KEYS)):
        raise _polars_errors.mismatch(values, grid)
    return rows


def short(features: pl.DataFrame, origin: int, names: pl.Series) -> ValueError:
    """Name a series whose history can't fill the features of a forecast."""
    engine = _library("polars")
    rows = features.filter(engine.col("step") == origin)
    date = rows["ds"].max()
    rows = rows.drop("ds")
    absent = names.filter(~names.is_in(rows["unique_id"].to_list()))
    late = rows.filter(engine.any_horizontal(engine.all().is_null()))
    if len(absent):
        text = f"{absent[0]} has no observations"
    else:
        name, row = late["unique_id"][0], late.row(0, named=True)
        column = next(key for key, value in row.items() if value is None)
        text = f"{name} has no {_polars_errors.source(column)}"
    if date is not None:
        start = str(date).removesuffix(" 00:00:00")
        text += f" for the forecast from {start}"
    more = len(absent) + late.height - 1
    if more:
        text += f", and {more} more series lack values"
    return ValueError(
        f"Unreleased or insufficient history for features. {text}. If a "
        "series starts late, use fewer windows or shorter lags or leave it "
        "out. If its values are published late, use only lags longer than "
        "the delay and no past columns"
    )


def planned(
    rows: pl.DataFrame, known: tuple[str, ...], lead: int
) -> pl.DataFrame:
    """Keep rows whose plan was published before their forecast was made."""
    engine = _library("polars")
    result = rows.filter(engine.col("known_at") < engine.col("ds")).drop_nulls(
        known
    )
    if rows.height and result.is_empty():
        when = "before"
        if lead > 1:
            unit = "periods" if lead > 2 else "period"
            when = f"more than {lead - 1} {unit} before"
        raise ValueError(
            f"No released training examples at lead {lead}. No plan was "
            f"published in time: known_at must be {when} ds at this lead. "
            "Use known_by_horizon to leave columns out of a lead"
        )
    return result


def matched(batch: pl.DataFrame, features: pl.DataFrame) -> pl.DataFrame:
    """Put the features beside each key, in the order of the series."""
    if batch["unique_id"].equals(features["unique_id"]):
        return batch.hstack(features.drop("unique_id"))
    return batch.join(features, on="unique_id").sort("unique_id")


def arranged(
    batches: list[pl.DataFrame], models: abc.Sequence[str]
) -> pl.DataFrame:
    """Join one batch per model and lead in order of model, series and date.

    Every batch lists the same series in the same order.
    """
    table = _library("polars").concat(batches, rechunk=True)
    rows = np.arange(table.height).reshape(len(models), -1, batches[0].height)
    order = sorted(range(len(models)), key=models.__getitem__)
    return table[rows[order].swapaxes(1, 2).ravel()]
