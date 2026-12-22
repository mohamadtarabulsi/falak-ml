# SPDX-License-Identifier: SUL-1.0
"""Selects the rows of a panel that a neural model can train on or read."""

from __future__ import annotations

import dataclasses
import warnings

import pandas as pd

from falak_ml.forecast import _calendar_errors
from falak_ml.forecast import _callers
from falak_ml.forecast import _ragged

_SHOWN = 5


def released(frame: pd.DataFrame, origin: pd.Timestamp) -> pd.DataFrame:
    """Keeps the dates before the first target that comes out too late."""
    late = frame.loc[frame["available_at"] >= origin, "ds"]
    if not late.empty:
        frame = frame[frame["ds"] < late.min()]
    if frame.empty:
        raise ValueError(
            "No common published history before origin. The first date has a "
            f"target with available_at on {origin} or later. Check that column"
        )
    return frame


def cutoff(
    frame: pd.DataFrame, schema: _ragged.Schema, origin: pd.Timestamp
) -> pd.Timestamp:
    """Checks the releases governing both observed targets and side inputs."""
    columns = ["available_at", *(["known_at"] if schema.known else [])]
    latest = frame[columns].max()
    for column in columns:
        if latest[column] >= origin:
            raise _calendar_errors.too_late(frame, column, origin)
    return latest.max()


def _named(sizes: pd.Series) -> str:
    """Lists the shortest series with their number of rows."""
    parts = [f"{key} ({size} rows)" for key, size in sizes[:_SHOWN].items()]
    if len(sizes) > _SHOWN:
        parts.append(f"{len(sizes) - _SHOWN} more")
    return ", ".join(parts)


def trainable(
    frame: pd.DataFrame,
    schema: _ragged.Schema,
    ids: pd.Index,
    recipe,
    held: int,
) -> tuple[pd.DataFrame, _ragged.Schema]:
    """Leaves out series without one complete training window.

    Args:
        frame: Released rows, sorted by series and date.
        schema: Input roles with the category levels of every series.
        ids: Every series the caller supplied.
        recipe: Supplies the context and block lengths.
        held: Validation blocks at the end of these rows.

    Returns:
        The rows of the other series, and the levels found in them. A
        warning names the series left out.

    Raises:
        ValueError: If no series is long enough.
    """
    needed = recipe.context + recipe.output_chunk_shift
    needed += recipe.block_size * (1 + held)
    parts = f"context={recipe.context} and block_size={recipe.block_size}"
    if recipe.output_chunk_shift:
        parts += f", plus output_chunk_shift={recipe.output_chunk_shift}"
    if held:
        parts += f", plus validation_windows={held}"
    sizes = frame.groupby("unique_id").size().reindex(ids, fill_value=0)
    short = sizes[sizes < needed].sort_values(kind="stable")
    if len(short) == len(sizes):
        raise ValueError(
            f"Training needs at least {needed} periods per series for "
            f"{parts}. The longest series, {sizes.idxmax()}, has "
            f"{sizes.max()}. Use a shorter context or block_size"
        )
    if short.empty:
        return frame, schema
    warnings.warn(
        f"Left out of training: {_named(short)}. A series needs {needed} "
        f"rows for {parts}. The fitted model can still forecast a series "
        f"that has {recipe.context} rows.",
        stacklevel=_callers.depth(),
    )
    frame = frame[~frame["unique_id"].isin(short.index)].copy()
    levels = _ragged.vocabulary(frame, [key for key, _ in schema.vocabulary])
    return frame, dataclasses.replace(schema, vocabulary=levels)


def check_ends(frame: pd.DataFrame) -> None:
    """Requires one last date, so that no fold sees another's future."""
    ends = frame.groupby("unique_id")["ds"].max()
    if ends.nunique() > 1:
        raise ValueError(
            f"Validation needs common end dates. {ends.idxmin()} ends at "
            f"{ends.min()} and {ends.idxmax()} at {ends.max()}. Fit on the "
            f"rows up to {ends.min()} of every series, or leave out those "
            "that end early. Then predict from the full history"
        )


def early(origin: pd.Timestamp, latest: pd.Timestamp) -> ValueError:
    """Explains a history that stops before the end of training."""
    return ValueError(
        "Prediction must follow the training cutoff. This history leads to "
        f"a forecast from {origin}, and training used values released up to "
        f"{latest}. Pass the latest rows of every series, including the one "
        "that ends last"
    )


def unread(sizes: pd.Series, context: int) -> ValueError:
    """Names the series that are shorter than the network's input."""
    short = sizes[sizes < context].sort_values(kind="stable")
    return ValueError(
        f"Prediction needs {context} periods per series, the context of this "
        f"model. Too short: {_named(short)}. Leave them out of history, or "
        "compare models with Predictor(min_history=...), which gives short "
        "series a baseline forecast"
    )
