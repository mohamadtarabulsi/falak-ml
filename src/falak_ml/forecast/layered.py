# SPDX-License-Identifier: SUL-1.0
"""Fits two layers of quantile ensembles on disjoint chronological windows."""

from collections import abc
import dataclasses

import numpy as np
import pandas as pd

from falak_ml.forecast import _blends_grid
from falak_ml.forecast import _distributions
from falak_ml.forecast import _layered_archive as archive
from falak_ml.forecast import objects
from falak_ml.forecast import _layered_quantiles_io as storage
from falak_ml.forecast import _quantile_layers as _layers
from falak_ml.forecast import _validation
from falak_ml.forecast import distribution
from falak_ml.forecast import stack_quantiles


def _schedule(rows: pd.DataFrame, windows: abc.Sequence[int]) -> pd.DataFrame:
    """Requires the entire panel at each origin to be released before use."""
    if (
        not isinstance(windows, abc.Sequence)
        or isinstance(windows, str)
        or len(windows) != 2
    ):
        raise ValueError("windows must give two training window counts")
    first, second = (_validation.positive(n, "windows") for n in windows)
    last = first + second
    observed = rows[rows["actual"].notna()]
    latest = observed.groupby("origin", sort=True)["available_at"].max()
    if len(latest) <= last:
        raise ValueError("Reserve at least one origin for holdout scoring")
    dates = latest.index
    parts = []
    for stage, start, stop, cutoff in (
        ("first", 0, first, dates[first]),
        ("second", first, last, dates[last]),
        ("holdout", last, len(dates), rows["origin"].max()),
    ):
        releases = latest.iloc[start:stop]
        eligible = releases < cutoff
        if not eligible.any():
            raise ValueError(
                f"No fully released windows in {stage}. Increase the "
                "window counts or spacing between forecast origins."
            )
        parts.append(
            releases.to_frame().assign(
                stage=stage, cutoff=cutoff, eligible=eligible
            )
        )
    return pd.concat(parts).reset_index()


def _dimensions(by: abc.Sequence[str]) -> tuple[str, ...]:
    """Accepts only grouping columns available at prediction time."""
    keys = _blends_grid.labels(by, "by")
    if not set(keys).issubset({"horizon", "unique_id"}):
        raise ValueError("Group by unique_id, horizon or both")
    return keys


def _output(
    rows: pd.DataFrame,
    levels: tuple[float, ...],
    values: np.ndarray,
    name: str,
) -> pd.DataFrame:
    """Flattens each row into increasing quantile order."""
    grid = _distributions.expand(rows, "quantile", np.asarray(levels))
    return grid.assign(model=name, prediction=values.ravel())


@dataclasses.dataclass(frozen=True, eq=False)
class LayeredQuantiles:
    """Frozen two-stage ensemble, validation schedule and independent scores.

    Attributes:
        backtest: Final predictions on eligible holdout origins only.
        leaderboard: Scores on those origins for all members and combinations.
        fits: Weights by member and fit group for each learned combination.
        schedule: Release, cutoff and eligibility by origin.
        cutoff: Earliest origin for applying the frozen combination.
        future: Final predictions at cutoff.
    """

    backtest: pd.DataFrame
    leaderboard: pd.DataFrame
    fits: pd.DataFrame
    schedule: pd.DataFrame
    cutoff: pd.Timestamp
    future: pd.DataFrame
    _first: _layers.Layer = dataclasses.field(repr=False)
    _second: _layers.Layer = dataclasses.field(repr=False)
    _levels: tuple[float, ...] = dataclasses.field(repr=False)

    _panel: _blends_grid.Panel = dataclasses.field(repr=False)

    @objects.writes
    def save(self, path, *, data_only: bool = False) -> None:
        """Writes a checked archive with frozen parameters and reports."""
        with objects.fallback(self, path, data_only):
            storage.save(self, path, _schedule, _evaluate)

    @classmethod
    @objects.reads
    def load(
        cls, path, *, trusted: bool = False, sha256: str | None = None
    ) -> "LayeredQuantiles":
        """Validates the archive and restores the ensemble without refitting."""
        if objects.stored(path):
            return objects.restored(path, cls, trusted)
        return storage.load(path, _schedule, _evaluate)

    def apply(self, future: pd.DataFrame) -> pd.DataFrame:
        """Applies both layers to new base forecasts at or after cutoff."""
        panel, levels = stack_quantiles.align(future, self._first.names)
        if levels != self._levels:
            raise ValueError("Expected the fitted quantile levels")
        if panel.rows["origin"].iat[0] < self.cutoff:
            raise ValueError("Forecast origin precedes the ensemble cutoff")
        features = _layers.augment(self._first, panel.points, panel.rows)
        values = self._second.apply(features, panel.rows)
        return _output(panel.rows, levels, values[:, :, -1], _layers.FINAL)


def _evaluate(
    panel: _blends_grid.Panel,
    levels: tuple[float, ...],
    schedule: pd.DataFrame,
    first: _layers.Layer,
    second: _layers.Layer,
) -> LayeredQuantiles:
    """Scores exactly the same released targets for every candidate."""
    holdout = schedule["stage"].eq("holdout") & schedule["eligible"]
    dates = schedule.loc[holdout, "origin"]
    use = panel.rows["origin"].isin(dates) | panel.rows["actual"].isna()
    rows = panel.rows.loc[use]
    features = _layers.augment(first, panel.points[use], rows)
    values = second.apply(features, rows)
    known = rows["actual"].notna()
    names = (*second.names, _layers.FINAL)
    predictions = [
        _output(rows[known], levels, values[known, :, i], name)
        for i, name in enumerate(names)
    ]
    live = rows[~known].drop(columns=_blends_grid.TRUTH)
    return LayeredQuantiles(
        backtest=predictions[-1],
        leaderboard=distribution.distribution_scores(
            pd.concat(predictions, ignore_index=True)
        ),
        fits=pd.concat([first.table(), second.table()], ignore_index=True),
        schedule=schedule,
        cutoff=live["origin"].iat[0],
        future=_output(live, levels, values[~known, :, -1], _layers.FINAL),
        _first=first,
        _second=second,
        _levels=levels,
        _panel=archive.compact(panel),
    )


def layered_quantiles(
    backtest: pd.DataFrame,
    future: pd.DataFrame,
    *,
    windows: abc.Sequence[int] = (4, 4),
    first_by: abc.Sequence[str] = ("unique_id",),
    by: abc.Sequence[str] = ("horizon",),
    ensemble_size: int = 16,
    candidates: abc.Sequence[str] | None = None,
) -> LayeredQuantiles:
    """Fits a two-layer quantile combination and scores a reserved tail.

    The first block trains greedy and linear combinations. The second block
    trains a convex combination of the original forecasts, those two blends,
    the mean and the median. All weights are common across quantiles. Each
    block discards entire origins unless every target was published strictly
    before the following block. The remaining origins form a holdout that
    never contributes to fitting or selection.

    Args:
        backtest: Historical quantile forecasts from probabilistic().
        future: Matching live forecasts at one later origin.
        windows: Counts of consecutive forecast origins allocated to each
            training stage before excluding late labels.
        first_by: Dimensions for first-stage fits, defaulting to each series.
        by: Dimensions for the second stage, defaulting to each horizon.
            Both grouping arguments accept unique_id, horizon, both or ().
        ensemble_size: Maximum greedy additions, retaining the best prefix.
        candidates: Ordered model subset. The first candidate breaks ties.
            Defaults to alphabetical order excluding ensemble, auto and vote.

    Returns:
        Frozen combination with live forecasts, weights, schedule and scores.
    """
    size = _validation.positive(ensemble_size, "ensemble_size")
    initial = _dimensions(first_by)
    final = _dimensions(by)
    names = None
    if candidates is not None:
        names = _blends_grid.labels(candidates, "candidates")
    if not isinstance(backtest, pd.DataFrame):
        raise ValueError("Expected historical quantile forecasts")
    panel, levels = stack_quantiles.align(future, names, backtest)
    if set(panel.names).intersection((*_layers.FIRST, _layers.FINAL)):
        raise ValueError("Reserved candidate name for a quantile layer")
    schedule = _schedule(panel.rows, windows)
    used = schedule[schedule["eligible"]]
    train = panel.rows["origin"].isin(
        used.loc[used["stage"] == "first", "origin"]
    )
    first = _layers.fit(
        panel.points[train],
        panel.rows[train],
        levels,
        panel.names,
        initial,
        ensemble_size=size,
    )
    validate = panel.rows["origin"].isin(
        used.loc[used["stage"] == "second", "origin"]
    )
    rows = panel.rows[validate]
    features = _layers.augment(first, panel.points[validate], rows)
    second = _layers.fit(
        features, rows, levels, (*panel.names, *_layers.FIRST), final
    )
    return _evaluate(panel, levels, schedule, first, second)
