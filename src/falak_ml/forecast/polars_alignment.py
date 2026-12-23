# SPDX-License-Identifier: SUL-1.0
"""Linear alignment on a sorted panel with contiguous, staggered series."""

from __future__ import annotations

from collections import abc
import dataclasses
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


def run_starts(ids: pl.Series) -> pl.Series:
    """Mark each row whose ID differs from the one above."""
    # An expression reads text twice as fast as two series.
    key = _library("polars").col("unique_id")
    changed = key.ne_missing(key.shift(1))
    return ids.to_frame("unique_id").select(changed).to_series()


def ordered(
    frame: pl.DataFrame, starts: pl.Series | None = None
) -> pl.DataFrame:
    """Order contiguous blocks by the normalized string ID when possible.

    Args:
        frame: Rows with an ID and a date.
        starts: The result of run_starts, if known.
    """
    ids = frame["unique_id"]
    dates = frame["ds"]
    if starts is None:
        starts = run_starts(ids)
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


def first_rows(steps: np.ndarray) -> np.ndarray:
    """Find the first row of each series, given consecutive steps per series.

    All series share their last step, so the next one never starts later.
    """
    return np.append(0, np.flatnonzero(steps[1:] <= steps[:-1]) + 1)


def series_names(frame: pl.DataFrame) -> pl.Series:
    """List the ID of every series of a sorted panel once."""
    return frame["unique_id"].gather(first_rows(frame["step"].to_numpy()))


def with_slot(history: pl.DataFrame, origin: int) -> pl.DataFrame:
    """Add one prediction slot per series and number the series.

    The history is sorted by series and step. The numbers replace the text
    IDs, which are slower to compare and copy.
    """
    engine = _library("polars")
    first = first_rows(history["step"].to_numpy())
    count = len(first)
    lengths = np.diff(first, append=history.height) + 1
    series = np.repeat(np.arange(count, dtype=np.uint32), lengths)
    slots = engine.DataFrame({"step": np.full(count, origin, dtype=np.int64)})
    order = np.arange(len(series), dtype=np.uint32) - series
    order[lengths.cumsum() - 1] = np.arange(history.height, len(series))
    frame = history.drop("unique_id")
    combined = engine.concat([frame, slots], how="diagonal")[order]
    return combined.with_columns(unique_id=engine.Series(series).set_sorted())


@dataclasses.dataclass(frozen=True)
class FeatureTable:
    """Issued features of every series and step in the order of the panel.

    Attributes:
        rows: The series number as unique_id, the step and one column per
            feature.
        ids: The text ID of each series number.
    """

    rows: pl.DataFrame
    ids: pl.Series

    def at(self, step: int) -> pl.DataFrame:
        """Return the features of one step with the text IDs."""
        rows = self.rows.drop("step")[(self.rows["step"] == step).arg_true()]
        return rows.with_columns(self.ids.gather(rows["unique_id"]))

    def without(self, names: abc.Collection[str]) -> FeatureTable:
        """Leave out some series. The others keep their numbers."""
        kept = (~self.ids.is_in(list(names))).to_numpy()
        numbers = self.rows["unique_id"].to_numpy()
        rows = self.rows.filter(kept[numbers])
        return dataclasses.replace(self, rows=rows)

    def issued(
        self, origin: int, names: pl.Series, date: object = None
    ) -> pl.DataFrame:
        """Ensure every series has usable inputs at a prediction step.

        Args:
            origin: Step to forecast from.
            names: ID of every series of the panel.
            date: Date of the step for the message, if known.
        """
        rows = self.at(origin)
        if rows.drop_nulls().height != len(names):
            raise short(rows, names, date)
        return rows


@dataclasses.dataclass(frozen=True)
class Pairs:
    """Complete feature rows and the panel rows of the same step.

    Attributes:
        rows: Row numbers in the feature table, or None for all rows in order.
        origins: Row numbers of the same series and steps in the panel.
        steps: The step at which each row of features was issued.
        ready: Whether the target of each panel row was released.
        origin: First step without a target.
    """

    rows: np.ndarray | None
    origins: np.ndarray
    steps: np.ndarray
    ready: np.ndarray
    origin: int

    def lead(self, lead: int) -> Pairs:
        """Select the pairs whose target at this lead was released.

        The origins become the rows of the targets.
        """
        # Steps are consecutive and all series share their last step, so
        # the target of a later step before the origin is as many rows below.
        delta = lead - 1
        chosen = self.steps < self.origin - delta
        if not self.ready.all():
            targets = self.origins + delta
            chosen &= self.ready.take(targets, mode="clip")
        kept = np.flatnonzero(chosen)
        if len(kept) == len(chosen):
            return dataclasses.replace(self, origins=self.origins + delta)
        rows = kept if self.rows is None else self.rows.take(kept)
        targets = self.origins.take(kept)
        targets += delta
        steps = self.steps.take(kept)
        return Pairs(rows, targets, steps, self.ready, self.origin)


def pairs(
    features: FeatureTable,
    frame: pl.DataFrame,
    origin: int,
    max_history: int | None,
    required: abc.Sequence[str] = (),
) -> Pairs:
    """Match the features issued before the origin to the rows of the panel.

    Rows need a value for each required name that is in the feature table.
    """
    engine = _library("polars")
    start = 0 if max_history is None else max(0, origin - max_history)
    issued = (engine.col("step") >= start) & (engine.col("step") < origin)
    table = features.rows
    rows, origins = (
        one.select(issued).to_series().arg_true().to_numpy()
        for one in (table, frame)
    )
    steps = table["step"].to_numpy()[rows]
    if not np.array_equal(steps, frame["step"].to_numpy()[origins]):
        raise ValueError("Training features and targets are misaligned")
    required = [name for name in required if name in table.columns]
    if required:
        known = engine.all_horizontal(engine.col(*required).is_not_null())
        complete = table.select(known).to_series().to_numpy()[rows]
        rows, origins, steps = (x[complete] for x in (rows, origins, steps))
    ready = frame.select(
        (engine.col("release") <= origin) & engine.col("y").is_not_null()
    )
    return Pairs(rows, origins, steps, ready.to_series().to_numpy(), origin)


def training(
    features: pl.DataFrame,
    frame: pl.DataFrame,
    selected: abc.Sequence[str],
    chosen: Pairs,
) -> pl.DataFrame:
    """Join issued features to the released targets of one lead.

    This empties the table of features column by column to save memory.
    """
    engine = _library("polars")
    targets = engine.Series(chosen.origins)
    names = [name for name in features.columns if name != "unique_id"]
    values = (features.drop_in_place(name) for name in names)
    if chosen.rows is not None:
        rows = engine.Series(chosen.rows)
        values = (column.gather(rows) for column in values)
    return engine.DataFrame(
        [
            frame["unique_id"].gather(targets),
            *values,
            *(frame[name].gather(targets) for name in selected),
        ]
    )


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


def short(rows: pl.DataFrame, names: pl.Series, date: object) -> ValueError:
    """Name a series whose history can't fill the features of a forecast."""
    engine = _library("polars")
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
        "series starts late, use shorter lags or leave it out, which "
        "fit_polars does with short='skip'. If its values are published "
        "late, use only lags longer than the delay and no past columns"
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
