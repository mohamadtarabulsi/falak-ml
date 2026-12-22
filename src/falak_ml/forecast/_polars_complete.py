# SPDX-License-Identifier: SUL-1.0
"""Features of regular panels for complete rows alone.

A table of features has a row for every step of every series, also for the
first steps, whose windows are incomplete. A single fit reads neither those
nor any text ID, so it can go from the targets to its training matrix.
"""

from __future__ import annotations

from collections import abc
import dataclasses
from typing import TYPE_CHECKING

import numpy as np

from falak_ml.forecast import (
    _window_sums,
    polars_alignment,
    polars_lags,
)
from falak_ml.forecast.data import _library

if TYPE_CHECKING:
    import polars as pl

    from falak_ml.forecast import polars_state


@dataclasses.dataclass(frozen=True)
class Complete:
    """Features of every row that has no missing one.

    Attributes:
        matrix: One row per feature and one column per row of the panel, with
            empty rows at the end for the date features.
        pairs: The panel row of each column of the matrix.
        following: Features of the prediction step after each series.
    """

    matrix: np.ndarray
    pairs: polars_alignment.Pairs
    following: polars_alignment.FeatureTable

    def issued(
        self, origin: int, names: pl.Series, date: object = None
    ) -> pl.DataFrame:
        """Ensure every series has usable inputs at the prediction step."""
        return self.following.issued(origin, names, date)

    def table(self, names: abc.Sequence[str]) -> pl.DataFrame:
        """Return the matrix as a table that shares its memory."""
        engine = _library("polars")
        steps = engine.Series("step", self.pairs.steps)
        return engine.DataFrame(
            [steps, *map(engine.Series, names, self.matrix)]
        )


def build(
    plan: polars_state.Plan, frame: pl.DataFrame, origin: int
) -> Complete | None:
    """Compute the features if all are windows over a regular panel.

    Args:
        plan: Definitions of the features.
        frame: All rows of the panel, whose targets can be transformed.
        origin: First step without a target.
    """
    lags = plan.lags
    if lags.pools or plan.fields.extra:
        return None
    requests = lags.local.complete()
    if not requests or not polars_lags.is_regular(frame):
        return None
    engine = _library("polars")
    steps = frame["step"].to_numpy()
    starts = polars_alignment.first_rows(steps)
    matrix, rows, following = _window_sums.complete(
        frame["y"].to_numpy(), starts, requests, len(plan.dates.names)
    )
    slots = engine.DataFrame(
        {
            "unique_id": np.arange(len(starts), dtype=np.uint32),
            "step": np.full(len(starts), origin, dtype=np.int64),
        }
    ).hstack(
        [
            engine.Series(name, values, nan_to_null=True)
            for name, values in zip(lags.names, following)
        ]
    )
    pairs = polars_alignment.Pairs(
        rows=None,
        origins=rows,
        steps=steps[rows],
        ready=np.ones(len(steps), dtype=bool),
        origin=origin,
    )
    ids = frame["unique_id"].gather(starts)
    return Complete(matrix, pairs, polars_alignment.FeatureTable(slots, ids))
