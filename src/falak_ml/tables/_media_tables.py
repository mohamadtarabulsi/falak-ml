# SPDX-License-Identifier: SUL-1.0
"""Prepares the media columns of a training table and judges their use."""

from collections import abc
import dataclasses
import functools
import math
import pathlib
import warnings

import numpy as np
import pandas as pd

from falak_ml.tables import _budget
from falak_ml.tables import _columns
from falak_ml.tables import _folds
from falak_ml.tables import _lineup
from falak_ml.tables import _media_copies
from falak_ml.tables import _media_read
from falak_ml.tables import _reports
from falak_ml.tables import _training
from falak_ml.tables import media_settings

# Rows from which one fold is enough to judge a column.
_MANY = 20_000
# Part of a time limit that may go into judging columns.
_SHARE = 0.1


@dataclasses.dataclass(frozen=True, eq=False)
class Media:
    """What was read from the photos, documents and texts of a table.

    Attributes:
        frame: The table with cells of numbers and words.
        columns: Roles with notes about what was read.
        unread: Files that couldn't be read, with the reason.
        reader: Reads the same columns of new tables. Nothing without them.
    """

    frame: pd.DataFrame
    columns: tuple[_columns.Column, ...]
    unread: pd.DataFrame
    reader: _media_read.Reader | None = None

    def at(self, rows: np.ndarray) -> "Media":
        """Names unread files by where their rows were before."""
        unread = self.unread.assign(
            row=rows[self.unread["row"].to_numpy(dtype=int)]
        )
        return dataclasses.replace(self, unread=unread)


def folder_of(data) -> pathlib.Path | None:
    """Returns the folder of a table that comes from a file, if known."""
    if isinstance(data, (str, pathlib.Path)):
        return pathlib.Path(data).parent
    return getattr(data, "attrs", {}).get("folder")


def warn_unread(unread: pd.DataFrame, level: int) -> None:
    """Names the first files that couldn't be read.

    Args:
        unread: Files with the reason.
        level: Calls between the user's line and this function.
    """
    if unread.empty:
        return
    shown = "; ".join(
        f"{item.file} in row {item.row} {item.problem}"
        for item in unread.head(3).itertuples()
    )
    more = "" if len(unread) <= 3 else "; ..."
    warnings.warn(
        f"Files that couldn't be read count as missing ({len(unread):,}): "
        f"{shown}{more}",
        UserWarning,
        stacklevel=level + 1,
    )


def _noted(column, reader, frame) -> _columns.Column:
    """Explains how a column was read, or why it can't be used."""
    if column.name not in reader.roles:
        return column
    cells = frame[column.name]
    if not any(cell.prints for cell in cells):
        return _columns.Column(
            column.name, "ignored", "none of its files could be read"
        )
    model = reader.model_name(column.role)
    note = reader.notes.get(_media_read.READS[column.role], "")
    if model is not None:
        note = f"read by {model}"
    parts = [part for part in (column.note, note) if part]
    return dataclasses.replace(column, note=", ".join(parts))


def read(
    frame: pd.DataFrame,
    columns: tuple[_columns.Column, ...],
    settings: media_settings.MediaSettings,
    folder: pathlib.Path | None,
) -> Media:
    """Reads the media columns, if there are any."""
    roles = {
        item.name: item.role for item in columns if item.role in _columns.MEDIA
    }
    if not roles:
        unread = pd.DataFrame(columns=list(_media_read.UNREAD))
        return Media(frame, columns, unread)
    reader = _media_read.Reader(settings, roles)
    frame, unread = reader.read(frame, folder)
    columns = tuple(_noted(item, reader, frame) for item in columns)
    if all(item.role == "ignored" for item in columns):
        first = unread.iloc[0] if len(unread) else None
        why = "" if first is None else f": {first.file} {first.problem}"
        raise ValueError(f"No input could be read{why}")
    return Media(frame, columns, unread, reader)


def together(
    media: Media,
    groups: pd.Series | None,
    answers: np.ndarray | None,
    folds: int,
) -> tuple[pd.Series | None, str | None]:
    """Extends the groups so that copies of a file share one.

    Args:
        media: Table that has been read.
        groups: Groups named by the user.
        answers: Class of each row, or nothing for numbers.
        folds: Number of test blocks.

    Returns:
        The groups for splitting, and a sentence when copies were found.
    """
    reader = media.reader
    if reader is None or not reader.settings.keep_copies_together:
        return groups, None
    if groups is not None and groups.isna().any():
        return groups, None
    found = _media_copies.groups(media.frame, groups)
    if found is None:
        return groups, None
    sizes = np.bincount(found)
    start = (
        f"{sizes[sizes > 1].sum():,} rows share a photo, document or text "
        "with another row, or nearly the same one. "
    )
    linked = pd.Series(found)
    fewest = len(sizes)
    if answers is not None:
        fewest = _folds.fewest(answers, linked)
    if fewest < 2 or len(sizes) < 2 * folds or sizes.max() > len(found) / 2:
        return groups, start + (
            "They are too many to keep on one side of each test, so the "
            "scores may be too good for files that are new."
        )
    return linked, start + (
        "Such rows were kept on one side of each test, as a model that has "
        "seen a copy would look too good. If new rows will repeat the files "
        "of the training rows, set keep_copies_together=False in "
        "MediaSettings."
    )


def _quick(lineup: abc.Mapping, classes: bool) -> dict:
    """Picks fast models, or the first one supplied by the user."""
    average = {"average": _lineup.average(classes)}
    if "linear" in lineup:
        return average | _lineup.quick(classes)
    first = [name for name in lineup if name != "average"][:1]
    return average | {name: lineup[name] for name in first}


def _lowest(
    table: _training.Table, folds: list, models, jobs, budget: _budget.Budget
) -> float | None:
    """Returns the smallest held-out error, or nothing if time ran out."""
    part = budget.part(_SHARE)
    results = table.compare(models, folds, jobs, part)
    if results.failures and not math.isinf(budget.left()):
        return None
    actual = table.target[results.rows]
    errors = [
        table.answers.loss(actual, values)
        for values in results.predictions.values()
    ]
    return min(errors)


def _without(folds: list[_folds.Fold], name: str) -> list:
    return [fold.without(name) for fold in folds]


def _some(folds: list, budget: _budget.Budget) -> list:
    """Takes one fold of a large table or if time is limited."""
    rows = len(folds[-1].train) + len(folds[-1].test)
    if rows > _MANY or not math.isinf(budget.left()):
        return folds[-1:]
    return folds


def _verdict(
    answers, item: _columns.Column, without: float, error: float
) -> _columns.Column:
    """Notes whether a column helps, and leaves it out if it doesn't."""
    score = _reports.change(answers, without, error)
    if without <= error:
        note = f"didn't make predictions better ({score})"
        return _columns.Column(item.name, "ignored", note)
    note = ", ".join(filter(None, [item.note, f"helps ({score})"]))
    return dataclasses.replace(item, note=note)


def useful(
    table: _training.Table,
    folds: list[_folds.Fold],
    lineup: abc.Mapping,
    jobs: int | None,
    budget: _budget.Budget,
) -> tuple[_training.Table, list[_folds.Fold]]:
    """Leaves out texts, documents and photos that don't lower the error.

    Quick models are scored on the same held-out rows with and without each
    column in turn, so that one of two photos that say the same is kept.

    Args:
        table: Training rows.
        folds: The same rows, encoded.
        lineup: Models that will compete.
        jobs: Folds to train at once.
        budget: Time for all models. Columns that a tenth of it is too short
            to judge are kept.
    """
    lowest = functools.partial(
        _lowest,
        table,
        models=_quick(lineup, table.answers.classes),
        jobs=jobs,
        budget=budget,
    )
    columns = {item.name: item for item in table.columns}
    judged, error = _some(folds, budget), None
    for name, item in columns.items():
        used = sum(other.role != "ignored" for other in columns.values())
        if item.role not in _columns.MEDIA or used < 2:
            continue
        if error is None:
            error = lowest(judged)
        fewer = _without(judged, name)
        without = None if error is None else lowest(fewer)
        if without is None:
            break
        columns[name] = _verdict(table.answers, item, without, error)
        if columns[name].role == "ignored":
            judged, error = fewer, without
            folds = _without(folds, name)
    kept = dataclasses.replace(table, columns=tuple(columns.values()))
    return kept, folds
